"""One-shot rephrase endpoint helpers (no questions_asked increment)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.services.rephrase import _topic_for_row, rephrase_session_message
from app.session_store import load_session, save_session, session_file_path

_REQUIRES_GRAPH = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def _seed_question_session(tmp_path, monkeypatch, *, rephrased=False, question_mode=True):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    sid = "admin_99"
    save_session(
        sid,
        messages=[
            {"role": "user", "content": "hi", "message_id": "msg_000_u"},
            {
                "role": "assistant",
                "content": "How old are you?",
                "message_id": "msg_000",
                "question_mode": question_mode,
                "rephrased": rephrased,
            },
        ],
        orchestrator={"question_mode": question_mode, "questions_asked": 3},
        clinical_checklist=[{"text": "low back pain", "kind": "ner_entity", "label": "symptom"}],
        session_phase="intake",
        intake={
            "turn_index": 1,
            "slots_being_asked": ["age"],
            "asked_factors": [],
            "question_reason": "amie_kg:ask_slot",
        },
    )
    return sid


def test_rephrase_rewrites_without_bumping_questions_asked(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="Could you tell me your age in years?",
    ):
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert out.ok
    assert out.questions_asked == 3
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "Could you tell me your age in years?"
    assert stored["messages"][1]["rephrased"] is True
    assert stored["orchestrator"]["questions_asked"] == 3


def test_rephrase_second_call_rejected(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch, rephrased=True)
    with patch("app.services.rephrase.rephrase_assistant_text") as mocked:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
        assert mocked.call_count == 0
    assert out.status == "already"
    assert out.questions_asked == 3


def test_rephrase_skips_non_question_bubbles(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch, question_mode=False)
    out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert out.status == "not_question"


def test_rephrase_index_fallback_skips_unlabeled_intro(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    sid = "admin_99"
    path = session_file_path(sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "session_id": sid,
                "messages": [
                    {"role": "assistant", "content": "Welcome."},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "How old are you?"},
                ],
                "orchestrator": {"question_mode": True, "questions_asked": 3},
                "intake_history": [
                    {
                        "turn_index": 1,
                        "message_id": "msg_000",
                        "slot_being_asked": "age",
                        "asked_factor": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="Could you tell me your age in years?",
    ):
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert out.ok
    assert out.questions_asked == 3
    stored = load_session(sid)
    assert stored["messages"][0]["content"] == "Welcome."
    assert stored["messages"][0].get("message_id") in (None, "")
    assert stored["messages"][2]["content"] == "Could you tell me your age in years?"
    assert stored["messages"][2]["rephrased"] is True


def test_rephrase_route_missing_session_is_message_not_found():
    client = TestClient(app)
    response = client.post(
        "/api/v1/rephrase",
        json={"session_id": "admin_404", "message_id": "msg_000"},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "message not found"


def test_merge_keeps_rephrased_content(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="What is your age?",
    ):
        rephrase_session_message(session_id=sid, message_id="msg_000")
    save_session(
        sid,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "How old are you?"},
        ],
    )
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "What is your age?"
    assert stored["messages"][1]["rephrased"] is True
    assert stored["messages"][1]["message_id"] == "msg_000"


def test_rephrase_rejects_empty_and_overlong_but_accepts_date_of_birth(tmp_path, monkeypatch):
    """Shape validation rejects empty/overlong output while accepting natural paraphrases."""
    sid = _seed_question_session(tmp_path, monkeypatch)
    stored = load_session(sid)
    assert stored["intake_history"][0]["message_id"] == "msg_000"

    save_session(
        sid,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "How old are you?"},
            {"role": "user", "content": "47"},
            {"role": "assistant", "content": "What sex were you assigned at birth?"},
        ],
        orchestrator={"question_mode": True, "questions_asked": 4, "slots_being_asked": ["sex"]},
        intake={
            "turn_index": 2,
            "slots_being_asked": ["sex"],
            "asked_factors": [],
            "question_reason": "amie_kg:ask_slot",
        },
    )
    stored = load_session(sid)
    assert stored["intake_history"][0]["message_id"] == "msg_000"
    assert stored["intake_history"][0]["slots_being_asked"] == ["age"]
    assert stored["intake_history"][1]["message_id"] == "msg_001"
    assert stored["orchestrator"]["slots_being_asked"] == ["sex"]

    original = "How old are you?"
    with patch("app.services.rephrase.rephrase_assistant_text", return_value=""):
        empty = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert empty.status == "rejected"
    assert empty.rephrased is False
    assert empty.response == original
    assert load_session(sid)["messages"][1]["content"] == original
    assert load_session(sid)["messages"][1].get("rephrased") is not True

    too_long = "How old are you in years? " + ("again " * 300)
    assert len(too_long) > 1200
    with patch("app.services.rephrase.rephrase_assistant_text", return_value=too_long):
        long = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert long.status == "rejected"
    assert long.rephrased is False
    assert load_session(sid)["messages"][1]["content"] == original

    # Paraphrase with none of the legacy age/old/year keywords is accepted and saved.
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="What is your date of birth?",
    ):
        dob = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert dob.ok
    assert dob.rephrased is True
    assert dob.response == "What is your date of birth?"
    assert load_session(sid)["messages"][1]["content"] == "What is your date of birth?"
    assert load_session(sid)["messages"][1]["rephrased"] is True


def test_rephrase_accepts_non_keyword_rewrite_and_missing_intake_metadata(tmp_path, monkeypatch):
    """Shape-only gate accepts non-keyword rewrites and bubbles lacking intake row metadata."""
    sid = _seed_question_session(tmp_path, monkeypatch)
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="What sex were you assigned at birth, male or female?",
    ):
        accepted = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert accepted.ok
    assert accepted.rephrased is True
    assert (
        load_session(sid)["messages"][1]["content"]
        == "What sex were you assigned at birth, male or female?"
    )

    # Bubble with no intake_history row still rephrases cleanly when shape-valid.
    sid_no_meta = "admin_98"
    save_session(
        sid_no_meta,
        messages=[
            {"role": "user", "content": "hi", "message_id": "msg_000_u"},
            {
                "role": "assistant",
                "content": "Could you clarify that?",
                "message_id": "msg_000",
                "question_mode": True,
                "rephrased": False,
            },
        ],
        orchestrator={"question_mode": True, "questions_asked": 1},
    )
    configured, generate = _patch_rephrase_model(
        [json.dumps({"text": "Can you share a little more detail about that?"})]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid_no_meta, message_id="msg_000")
    assert out.ok
    assert out.rephrased is True
    assert "Required topic:" not in _rephrase_prompt_at(mock_gen, 0)
    assert (
        load_session(sid_no_meta)["messages"][1]["content"]
        == "Can you share a little more detail about that?"
    )


@_REQUIRES_GRAPH
def test_rephrase_prompt_uses_bubbles_own_row_topic_not_latest_orchestrator_slot(
    tmp_path, monkeypatch
):
    """Prompt includes the target bubble's own row topic rather than latest orchestrator slot."""
    from app.domains import get_domain_pack
    from app.services.graphrag.ontology import get_factor_question_spec

    pack = get_domain_pack()
    age_brief = pack.hpi_slot_spec("age").intake_brief
    sex_brief = pack.hpi_slot_spec("sex").intake_brief
    prov_brief = pack.hpi_slot_spec("provocative").intake_brief

    sid = _seed_question_session(tmp_path, monkeypatch)
    save_session(
        sid,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "How old are you?", "question_mode": True},
            {"role": "user", "content": "47"},
            {
                "role": "assistant",
                "content": "What biological sex were you assigned at birth?",
                "question_mode": True,
            },
        ],
        orchestrator={
            "question_mode": True,
            "questions_asked": 2,
            "slots_being_asked": ["sex"],
        },
        intake={
            "turn_index": 2,
            "slots_being_asked": ["sex"],
            "asked_factors": [],
            "question_reason": "amie_kg:ask_slot",
        },
    )
    configured, generate = _patch_rephrase_model(
        [json.dumps({"text": "What is your date of birth?"})]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert out.ok
    assert out.rephrased is True
    prompt = _rephrase_prompt_at(mock_gen, 0)
    assert age_brief in prompt
    assert sex_brief not in prompt
    assert load_session(sid)["messages"][1]["content"] == "What is your date of birth?"

    # Factor bubble: prompt includes factor name + FactorQuestionSpec.intent.
    sid_factor = "admin_97"
    spec = get_factor_question_spec("Saddle anaesthesia")
    assert spec is not None and spec.intent
    save_session(
        sid_factor,
        messages=[
            {"role": "user", "content": "my back hurts", "message_id": "msg_000_u"},
            {
                "role": "assistant",
                "content": spec.fallback,
                "message_id": "msg_000",
                "question_mode": True,
                "rephrased": False,
            },
        ],
        orchestrator={
            "question_mode": True,
            "questions_asked": 2,
            "slots_being_asked": ["provocative"],
        },
        intake={
            "turn_index": 1,
            "slots_being_asked": [],
            "asked_factors": ["Saddle anaesthesia"],
            "question_reason": "amie_kg:ask_factor",
        },
    )
    configured_f, generate_f = _patch_rephrase_model(
        [json.dumps({"text": "Have you noticed any numbness where you would sit on a saddle?"})]
    )
    with configured_f, generate_f as mock_gen_f:
        out_f = rephrase_session_message(session_id=sid_factor, message_id="msg_000")
    assert out_f.ok
    prompt_f = _rephrase_prompt_at(mock_gen_f, 0)
    assert "Saddle anaesthesia" in prompt_f
    assert spec.intent in prompt_f
    assert prov_brief not in prompt_f


def test_rephrase_route_validation_failure_is_200(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    client = TestClient(app)
    with patch("app.services.rephrase.rephrase_assistant_text", return_value=""):
        response = client.post(
            "/api/v1/rephrase",
            json={"session_id": sid, "message_id": "msg_000"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["rephrased"] is False
    assert body["response"] == "How old are you?"
    assert body["question_mode"] is True
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "How old are you?"
    assert stored["messages"][1].get("rephrased") is not True


def _rephrase_prompt_at(mock_gen, index: int) -> str:
    messages = mock_gen.call_args_list[index].args[0]
    return messages[0]["content"]


def _patch_rephrase_model(side_effect):
    configured = patch(
        "app.services.intake_llm.generator_model_configured",
        return_value=True,
    )
    generate = patch(
        "app.services.intake_llm.generate_from_messages",
        side_effect=side_effect,
    )
    return configured, generate


def test_rephrase_different_wording_calls_model_once(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model(
        [json.dumps({"text": "Could you tell me your age in years?"})]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 1
    prompt = _rephrase_prompt_at(mock_gen, 0)
    assert "The rewritten wording must differ from the original. Do not copy it." in prompt
    assert "Previous wording:" not in prompt
    assert out.ok
    assert out.rephrased is True
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "Could you tell me your age in years?"
    assert stored["messages"][1]["rephrased"] is True


def test_rephrase_identical_output_retries_once(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model(
        [
            json.dumps({"text": "How old are you?"}),
            json.dumps({"text": "Could you tell me your age in years?"}),
        ]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 2
    first = _rephrase_prompt_at(mock_gen, 0)
    second = _rephrase_prompt_at(mock_gen, 1)
    assert "Previous wording:" not in first
    assert (
        "Your previous wording matched the original and must differ, "
        "while keeping the same clinical task."
    ) in second
    assert "Previous wording:\nHow old are you?" in second
    assert out.ok
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "Could you tell me your age in years?"
    assert stored["messages"][1]["rephrased"] is True


def test_rephrase_identical_retry_is_rejected(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model(
        [
            json.dumps({"text": "How old are you?"}),
            json.dumps({"text": "  How old are you?  "}),
        ]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 2
    assert out.status == "rejected"
    assert out.rephrased is False
    assert out.response == "How old are you?"
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "How old are you?"
    assert stored["messages"][1].get("rephrased") is not True


def test_rephrase_empty_output_does_not_retry(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model([json.dumps({"text": ""})])
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 1
    assert out.status == "rejected"
    assert out.rephrased is False
    assert load_session(sid)["messages"][1]["content"] == "How old are you?"


def test_rephrase_first_call_failure_is_unavailable(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model(RuntimeError("down"))
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 1
    assert out.status == "unavailable"
    assert out.rephrased is False
    assert load_session(sid)["messages"][1]["content"] == "How old are you?"
    assert load_session(sid)["messages"][1].get("rephrased") is not True


def test_rephrase_retry_failure_keeps_the_button(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    configured, generate = _patch_rephrase_model(
        [json.dumps({"text": "How old are you?"}), RuntimeError("down")]
    )
    with configured, generate as mock_gen:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mock_gen.call_count == 2
    assert out.status == "rejected"
    assert out.rephrased is False
    assert load_session(sid)["messages"][1]["content"] == "How old are you?"


def test_rephrase_copied_text_is_not_saved(tmp_path, monkeypatch):
    sid = _seed_question_session(tmp_path, monkeypatch)
    with patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="How old are you?",
    ) as mocked:
        out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert mocked.call_count == 1
    assert out.status == "rejected"
    assert out.rephrased is False
    assert out.response == "How old are you?"
    stored = load_session(sid)
    assert stored["messages"][1]["content"] == "How old are you?"
    assert stored["messages"][1].get("rephrased") is not True


def test_rephrase_succeeds_without_graph_csvs(tmp_path, monkeypatch):
    """KG-free / missing-CSV rephrase never crashes and falls back to raw factor names."""
    sid = _seed_question_session(tmp_path, monkeypatch)

    def _missing_ontology(_pack):
        raise FileNotFoundError("no v6 graph CSV pack")

    with patch(
        "app.services.rephrase.load_ontology_for_pack",
        side_effect=_missing_ontology,
    ) as mock_ont, patch(
        "app.services.rephrase.rephrase_assistant_text",
        return_value="Could you share your age?",
    ):
        out = rephrase_session_message(session_id=sid, message_id="msg_000")

    assert out.ok
    assert out.response == "Could you share your age?"
    # HPI-slot-only bubble should never even attempt to load the ontology.
    assert mock_ont.call_count == 0

    # Factor bubble with missing CSV falls back gracefully to raw factor names (single load attempt).
    with patch(
        "app.services.rephrase.load_ontology_for_pack",
        side_effect=_missing_ontology,
    ) as mock_ont_factor:
        topic = _topic_for_row(
            {"slots_being_asked": [], "asked_factors": ["Fever", "Night pain"]}
        )
    assert mock_ont_factor.call_count == 1
    assert topic == "Fever; Night pain"

