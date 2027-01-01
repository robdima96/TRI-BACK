"""Session DomainPack: assumed LBP chief complaint, pack paths, and multi-domain isolation."""

from dataclasses import replace

import pytest

from app.domains import (
    DEFAULT_DOMAIN_ID,
    PROFILE_SYMPTOM_SOURCE,
    DomainPack,
    ThresholdRule,
    bind_domain_pack,
    get_domain_pack,
    graph_client_for_pack,
    load_ontology_for_pack,
    seed_profile_symptom,
)
from app.domains.low_back import LOW_BACK_INTRO_MESSAGE
from app.orchestrator.dormant import detect_symptom_change
from app.orchestrator.nodes import preprocess_and_safety_node
from app.services.amie_kg.analyzer import passes_threshold_gate
from app.services.amie_kg.kg_board import build_kg_board, compute_open_hpi_slots
from app.services.graphrag.local_graph import get_graph_client
from app.services.graphrag.ontology import load_ontology, render_ontology_card
from app.services.graphrag.pack_paths import (
    DEFAULT_CSV_PATH,
    DEFAULT_FACTORS_PATH,
    DEFAULT_INVENTORY_PATH,
)
from app.services.wording_checks import has_banned_abbreviation

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_low_back_is_the_default_domain_pack():
    pack = get_domain_pack()
    assert pack.id == DEFAULT_DOMAIN_ID
    assert pack.symptom_text == "low back pain"
    assert pack.assumes_symptom is True
    assert pack.intro_message == LOW_BACK_INTRO_MESSAGE
    assert "concerning patterns" in pack.intro_message
    assert pack.graph_csv == DEFAULT_CSV_PATH
    assert pack.graph_factors == DEFAULT_FACTORS_PATH
    assert pack.graph_inventory == DEFAULT_INVENTORY_PATH
    assert pack.graph_version == DEFAULT_CSV_PATH.stem


def test_unknown_domain_id_falls_back_to_low_back():
    assert get_domain_pack("knee").id == DEFAULT_DOMAIN_ID


def test_bind_stamps_first_turn_and_ignores_later_request():
    state: dict = {"requested_triage_profile_id": "low_back"}
    first = bind_domain_pack(state)
    assert first.id == "low_back"
    assert state["triage_profile_id"] == "low_back"

    state["requested_triage_profile_id"] = "knee"
    second = bind_domain_pack(state)
    assert second.id == "low_back"
    assert state["triage_profile_id"] == "low_back"


def test_preprocess_seeds_profile_symptom_before_any_user_span():
    pack = get_domain_pack()
    state: dict = {"clinical_checklist": [], "message": "I have pain."}
    preprocess_and_safety_node(state)
    rows = state["clinical_checklist"]
    assert any(
        r.get("source") == PROFILE_SYMPTOM_SOURCE
        and r.get("label") == "symptom"
        and r.get("text") == "low back pain"
        for r in rows
    )
    open_slots = compute_open_hpi_slots(rows, pack=pack)
    assert "symptom_anchor" not in open_slots
    assert open_slots == list(pack.hpi_slot_names)


def test_seed_is_idempotent():
    state: dict = {"triage_profile_id": "low_back", "clinical_checklist": []}
    seed_profile_symptom(state)
    seed_profile_symptom(state)
    seeds = [
        r
        for r in state["clinical_checklist"]
        if r.get("source") == PROFILE_SYMPTOM_SOURCE
    ]
    assert len(seeds) == 1


def test_unassumed_pack_does_not_seed_symptom(monkeypatch):
    bare = replace(get_domain_pack(), symptom_text="")
    assert bare.assumes_symptom is False
    monkeypatch.setattr(
        "app.domains.registry.get_domain_pack", lambda _id=None: bare
    )
    state: dict = {"triage_profile_id": "bare", "clinical_checklist": []}
    seed_profile_symptom(state)
    assert state["clinical_checklist"] == []


def test_kg_board_uses_pack_and_skips_symptom_anchor():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    state: dict = {"clinical_checklist": [], "message": "I have pain."}
    preprocess_and_safety_node(state)
    board = build_kg_board(
        state,
        pack=pack,
        ontology=ontology,
        max_questions=20,
    )
    assert "symptom_anchor" not in board["open_hpi_slots"]
    assert "age" in board["open_hpi_slots"]


def test_pack_helpers_thread_pack_paths():
    pack = get_domain_pack()
    ont = load_ontology_for_pack(pack)
    via_paths = load_ontology(
        csv_path=pack.graph_csv,
        factors_path=pack.graph_factors,
        inventory_path=pack.graph_inventory,
    )
    assert ont is via_paths
    assert ont.graph_version == pack.graph_version
    assert ont.graph_version != "red_flags/v1"
    client = graph_client_for_pack(pack)
    assert client is get_graph_client(csv_path=pack.graph_csv)


def test_domain_pack_isolates_ontology_note_rules_abbrevs_and_reopen_cues():
    lbp_pack = get_domain_pack()
    ontology = load_ontology_for_pack(lbp_pack)

    lbp_card = render_ontology_card(ontology, pack=lbp_pack)
    assert "Non-specific Mechanical Cause is the common default" in lbp_card

    custom_pack = DomainPack(
        id="knee_test",
        assistant_name="TRI-KNEE",
        domain_label="knee pain",
        symptom_text="knee pain",
        intro_message="Hi, I'm TRI-KNEE.",
        default_condition="Patellofemoral Pain",
        ontology_conditions_note="Patellofemoral Pain is the common default",
        graph_csv=lbp_pack.graph_csv,
        graph_factors=lbp_pack.graph_factors,
        graph_inventory=lbp_pack.graph_inventory,
        graph_version="knee_v1",
        threshold_rules=(
            ThresholdRule(
                factor="Age over 65",
                kind="age",
                threshold=65,
                comparator=">",
                slot="age",
            ),
        ),
        banned_abbreviations={"ACL": "front knee ligament tear"},
        symptom_change_cues=(r"locking", r"buckling"),
    )

    custom_card = render_ontology_card(ontology, pack=custom_pack)
    assert "Patellofemoral Pain is the common default" in custom_card
    assert "Non-specific Mechanical Cause is the common default" not in custom_card

    assert passes_threshold_gate("Age over 65", "I am 60", pack=custom_pack) == "denied"
    assert passes_threshold_gate("Age over 65", "I am 70", pack=custom_pack) == "affirmed"
    assert has_banned_abbreviation("Possible ACL tear", pack=custom_pack) is True
    assert has_banned_abbreviation("Possible CES", pack=custom_pack) is False
    assert detect_symptom_change(message="My knee is locking up", pack=custom_pack) is True
    assert detect_symptom_change(message="Saddle numbness", pack=custom_pack) is False


def test_draft_ask_computes_clarification_packet_once(monkeypatch):
    import json

    from app.services.amie_kg import prompts as prompts_mod
    from app.services.amie_kg import reasoner as reasoner_mod
    from app.services.amie_kg.reasoner import DecideOutcome, draft_and_verify_reply
    from app.services.amie_kg.trace_schemas import AgentTrace

    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    calls = {"n": 0}
    orig = prompts_mod.build_kg_clarification_packet

    def _counted(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(prompts_mod, "build_kg_clarification_packet", _counted)
    monkeypatch.setattr(reasoner_mod, "build_kg_clarification_packet", _counted)

    board = build_kg_board(
        {"clinical_checklist": [], "factor_states": {}},
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    outcome = DecideOutcome(
        decision="ask",
        target_conditions=["CES"],
        target_factors=["Saddle anaesthesia"],
    )
    draft = draft_and_verify_reply(
        {
            "clinical_checklist": [],
            "factor_states": {},
            "asked_factors": ["Saddle anaesthesia"],
            "patient_question": "What do you mean by saddle numbness?",
            "messages": [{"role": "user", "content": "What do you mean by saddle numbness?"}],
        },
        kg_board=board,
        outcome=outcome,
        pack=pack,
        ontology=ontology,
        model=lambda _m: json.dumps(
            {
                "critique": "Answers the patient question plainly and asks the target question.",
                "patient_response": (
                    "Saddle numbness means losing feeling where you would sit on a bicycle saddle. "
                    "Have you noticed any numbness in your groin or buttocks?"
                ),
            }
        ),
    )
    assert draft.ok is True
    assert calls["n"] == 1
    trace = AgentTrace()
    assert trace.mode == "amie_kg"
    assert not hasattr(trace, "compact")
    assert not hasattr(trace, "available_tools")
