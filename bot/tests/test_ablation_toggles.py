"""Unit tests for Workstream 2: centralized ablation toggles and thinking_level."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.config import (
    DEFAULT_KG_BOARD_SORT,
    DEFAULT_THINKING_LEVEL,
    Settings,
    _normalize_disposition_mode,
    _normalize_kg_board_sort,
    _normalize_thinking_level,
    bind_ablation_toggles,
    closing_prompt_enabled,
    effective_kg_board_sort,
    settings,
    triage_floor_clamp_enabled,
)
from app.domains import get_domain_pack, load_ontology_for_pack
from app.orchestrator.closing_prompt import offer_closing_prompt
from app.orchestrator.nodes import preprocess_and_safety_node
from app.orchestrator.session_resume import resume_values_from_session
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.llm_adapter import call_llm_model
from app.services.amie_kg.prompts import build_decide_messages
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.services.amie_kg.reasoner import (
    InvalidDecisionError,
    decide_next_action,
    enforce_safety_rails,
)
from app.services.generator_backends import generate_vertex
from app.services.graphrag.ontology import render_ontology_card
from app.session_enrichment import build_orchestrator_snapshot, default_session_fields
from app.session_store import load_session, save_session


def test_config_normalizers_and_settings_defaults():
    s = Settings()
    assert s.thinking_level == DEFAULT_THINKING_LEVEL == "MINIMAL"
    assert s.triage_floor_clamp is True
    assert s.closing_prompt is True
    assert s.kg_board_sort == DEFAULT_KG_BOARD_SORT == "heuristic"
    assert s.openai_strict_schema is True

    assert _normalize_thinking_level(None) == "MINIMAL"
    assert _normalize_thinking_level("low") == "LOW"
    assert _normalize_thinking_level("MEDIUM") == "MEDIUM"
    assert _normalize_thinking_level(" high ") == "HIGH"
    assert _normalize_thinking_level("bogus") == "MINIMAL"

    assert _normalize_kg_board_sort(None) == "heuristic"
    assert _normalize_kg_board_sort("ALPHABETICAL") == "alphabetical"
    assert _normalize_kg_board_sort(" heuristic ") == "heuristic"
    assert _normalize_kg_board_sort("random") == "heuristic"

    assert _normalize_disposition_mode("amie_kg") == "amie_kg"
    assert _normalize_disposition_mode("llm") == "amie_kg"
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    assert _normalize_disposition_mode("amie_llm") == "amie_llm"
    assert _normalize_disposition_mode("AMIE_LLM") == "amie_llm"
    assert _normalize_disposition_mode("free_llm") == "free_llm"
    assert _normalize_disposition_mode("FREE_LLM") == "free_llm"


def test_thinking_level_wired_in_llm_adapter_and_vertex(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "thinking_level", "MEDIUM")
    seen: dict[str, object] = {}

    def fake_generate(messages, **kwargs):
        seen.update(kwargs)
        return '{"ok": true}'

    call_llm_model(
        [{"role": "user", "content": "hi"}],
        schema={"type": "object"},
        generate_fn=fake_generate,
        unconfigured_error=lambda: RuntimeError("unconfigured"),
    )
    assert seen["thinking_level"] == "MEDIUM"

    seen.clear()
    call_llm_model(
        [{"role": "user", "content": "hi"}],
        schema={"type": "object"},
        generate_fn=fake_generate,
        unconfigured_error=lambda: RuntimeError("unconfigured"),
        thinking_level="LOW",
    )
    assert seen["thinking_level"] == "LOW"

    # Vertex path uses settings.thinking_level when thinking_level=None
    captured: dict[str, object] = {}

    class FakePart:
        @staticmethod
        def from_text(*, text):
            return {"text": text}

    class FakeContent:
        def __init__(self, *, role, parts):
            self.role = role
            self.parts = parts

    class FakeThinkingConfig:
        def __init__(self, **kwargs):
            captured["thinking"] = kwargs

    class FakeGenConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeTypes:
        Part = FakePart
        Content = FakeContent
        ThinkingConfig = FakeThinkingConfig
        GenerateContentConfig = FakeGenConfig

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            answer = MagicMock(thought=False, text="ok")
            content = MagicMock(parts=[answer])
            candidate = MagicMock(content=content, finish_reason="STOP", safety_ratings=None)
            return MagicMock(candidates=[candidate], text="ok")

    class FakeClient:
        models = FakeModels()

    import app.services.generator_backends as gb

    monkeypatch.setattr(settings, "generator_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(gb, "_vertex_client", FakeClient())
    monkeypatch.setattr(gb, "_genai_types", lambda: FakeTypes)

    out = generate_vertex(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        thinking_level=None,
    )
    assert out == "ok"
    assert captured["thinking"]["thinking_level"] == "MEDIUM"


def test_triage_floor_clamp_toggle_enforces_or_bypasses():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    board = build_kg_board(
        {"questions_asked": 2, "factor_states": {"Saddle anaesthesia": "affirmed"}},
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    raw = {
        "decision": "advise",
        "concluded_condition": "CES",
        "triage_level": "routine_care",
        "cited_factors": ["Saddle anaesthesia"],
    }

    clamped = enforce_safety_rails(
        raw,
        kg_board=board,
        pack=pack,
        ontology=ontology,
        triage_floor_clamp=True,
    )
    assert clamped.triage_level == "emergency_care"
    assert clamped.agent_below_floor_clamped is True
    assert clamped.triage_escalated_by_agent is False
    assert "rail_override:triage_floor_clamped:routine_care->emergency_care" in clamped.notes

    bypassed = enforce_safety_rails(
        raw,
        kg_board=board,
        pack=pack,
        ontology=ontology,
        triage_floor_clamp=False,
    )
    assert bypassed.triage_level == "routine_care"
    assert bypassed.graph_minimum_triage_level == "emergency_care"
    assert bypassed.agent_triage_level == "routine_care"
    assert bypassed.agent_below_floor_clamped is False
    assert bypassed.triage_escalated_by_agent is False
    assert "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care" in bypassed.notes

    # Invalid triage_level is still rejected even when clamping is disabled.
    with pytest.raises(InvalidDecisionError):
        enforce_safety_rails(
            {**raw, "triage_level": "not_a_level"},
            kg_board=board,
            pack=pack,
            ontology=ontology,
            triage_floor_clamp=False,
        )


def test_closing_prompt_ablation_toggle(monkeypatch: pytest.MonkeyPatch):
    base_state = {
        "risk_hits": [],
        "awaiting_closing_symptoms": False,
        "symptoms_changed": False,
    }
    assert offer_closing_prompt(base_state) is True

    # State-stamped False overrides settings=True
    state_off = {**base_state, "ablation_toggles": {"closing_prompt": False}}
    assert offer_closing_prompt(state_off) is False

    # Settings=False applies when state has no stamp
    monkeypatch.setattr(settings, "closing_prompt", False)
    assert offer_closing_prompt(base_state) is False
    # State-stamped True stays sticky over settings=False
    state_on = {**base_state, "ablation_toggles": {"closing_prompt": True}}
    assert offer_closing_prompt(state_on) is True


def test_decide_next_action_respects_state_ablation_toggles():
    import json

    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    state = {
        "session_phase": "intake",
        "questions_asked": 3,
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "clinical_checklist": [],
        "risk_hits": [],
        "ablation_toggles": {
            "triage_floor_clamp": False,
            "closing_prompt": False,
            "kg_board_sort": "heuristic",
        },
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)
    reply = json.dumps(
        {
            "thought": "Conclude CES with routine care for ablation test.",
            "decision": "advise",
            "target_conditions": [],
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "CES",
            "triage_level": "routine_care",
            "cited_factors": ["Saddle anaesthesia"],
            "rationale": "Testing ablation toggles.",
        }
    )
    outcome = decide_next_action(
        state,
        kg_board=board,
        pack=pack,
        ontology=ontology,
        model=lambda _msgs: reply,
    )
    # closing_prompt=False -> directly advise (not closing_prompt)
    assert outcome.decision == "advise"
    # triage_floor_clamp=False -> keeps raw routine_care
    assert outcome.triage_level == "routine_care"
    assert outcome.agent_below_floor_clamped is False
    assert "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care" in outcome.notes


def test_kg_board_sort_alphabetical_across_board_ontology_and_prompt():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    state = {
        "questions_asked": 1,
        "factor_states": {
            "Previous cancer": "affirmed",
            "Neuro sensory deficit": "affirmed",
        },
        "opened_neighborhoods": ["Infection"],
        "clinical_checklist": [],
        "ablation_toggles": {
            "triage_floor_clamp": True,
            "closing_prompt": True,
            "kg_board_sort": "alphabetical",
        },
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)
    assert board["sort_mode"] == "alphabetical"

    ddx_names = [row["condition"] for row in board["working_ddx"]]
    assert ddx_names == sorted(ddx_names, key=str.casefold)

    opened_names = [row["condition"] for row in board["opened_conditions"]]
    assert opened_names == sorted(opened_names, key=str.casefold)

    unopened_names = [row["condition"] for row in board["unopened_conditions"]]
    assert unopened_names == sorted(unopened_names, key=str.casefold)

    gap_factors = [row["factor"] for row in board["kg_gaps"]]
    assert gap_factors == sorted(gap_factors, key=str.casefold)

    # Ontology card sorts conditions and factors alphabetically when sort_mode="alphabetical"
    card_alpha = render_ontology_card(ontology, pack=pack, sort_mode="alphabetical")
    expected_conds_line = "  " + ", ".join(sorted(ontology.conditions, key=str.casefold))
    assert expected_conds_line in card_alpha

    cond_lines = [
        line.strip()
        for line in card_alpha.splitlines()
        if line.startswith("  ") and ": " in line
    ]
    cond_headers = [line.split(": ", 1)[0] for line in cond_lines]
    assert cond_headers == sorted(cond_headers, key=str.casefold)

    for line in cond_lines:
        _, rhs = line.split(": ", 1)
        factors_rendered = [p.replace(" (derived/non-askable)", "") for p in rhs.split(", ")]
        assert factors_rendered == sorted(factors_rendered, key=str.casefold)

    # Step 2 prompt receives alphabetical ontology card when kg_board has sort_mode="alphabetical"
    messages = build_decide_messages(state, kg_board=board, ontology=ontology, pack=pack)
    assert expected_conds_line in messages[0]["content"]


def test_ablation_toggles_sticky_binding_snapshot_save_and_resume(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "triage_floor_clamp", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(settings, "kg_board_sort", "alphabetical")

    defaults = default_session_fields("sess-ablation-1")
    assert defaults["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    state = preprocess_and_safety_node(
        {
            "session_id": "sess-ablation-1",
            "message": "My lower back hurts.",
            "clinical_checklist": [],
        }
    )
    assert state["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    # Flip global settings back to defaults; stamped state must stay sticky!
    monkeypatch.setattr(settings, "triage_floor_clamp", True)
    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "kg_board_sort", "heuristic")

    assert triage_floor_clamp_enabled(state) is False
    assert closing_prompt_enabled(state) is False
    assert effective_kg_board_sort(state) == "alphabetical"

    # Re-running bind_ablation_toggles or preprocess keeps the stamped values
    assert bind_ablation_toggles(state) == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    snap = build_orchestrator_snapshot(state, turn_index=1)
    assert snap["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    save_session(
        "sess-ablation-1",
        clinical_checklist=state["clinical_checklist"],
        orchestrator=snap,
        ablation_toggles=state["ablation_toggles"],
        session_phase="intake",
    )
    loaded = load_session("sess-ablation-1")
    assert loaded is not None
    assert loaded["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    resumed = resume_values_from_session(loaded)
    assert resumed["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }

    # Also verify fallback to orchestrator.ablation_toggles if root key is absent
    loaded_no_root = dict(loaded)
    loaded_no_root.pop("ablation_toggles", None)
    resumed_from_orch = resume_values_from_session(loaded_no_root)
    assert resumed_from_orch["ablation_toggles"] == {
        "triage_floor_clamp": False,
        "closing_prompt": False,
        "kg_board_sort": "alphabetical",
    }
