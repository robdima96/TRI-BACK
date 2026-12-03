"""Phase 2 regression tests: clinical safety, polarity, regexes, wording, and RAG lexical noise."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.config import settings
from app.orchestrator.dormant import DORMANT_REPLY
from app.orchestrator.factor_answers import _synonym_span, polarity_for_factor_reply
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.intake_slots import question_template
from app.orchestrator.question_planner import _question_matches_factor
from app.orchestrator.relevance_ranker import eligible_neighbour_factors
from app.schemas import ChecklistItem, ClinicalChecklist
from app.services.agentic_graph_rag.ontology import get_factor_question_spec, load_ontology
from app.services.agentic_graph_rag.route_chart import supported_polarity
from app.services.encoder import _AGE_VALUE_PATTERNS, build_clinical_checklist
from app.services.policy import hits_for_clinical_path
from app.services.rag.chunk_retrieval import (
    _IndexedDoc,
    _checklist_search_patterns,
    invalidate_lexical_doc_index,
    match_checklist_to_chroma_chunks,
)
from app.services.rag.factor_matcher import (
    affirmed_factor_names,
    build_factor_matching_audit,
    match_checklist_to_factors,
    match_turn_to_factors,
    merge_factor_states,
)
from app.services.rag.factor_polarity import map_span_into_message, polarity_for_span
from app.services.utterance_spans import split_idea_spans
from app.services.wording_checks import (
    _sentences,
    advice_failures,
    dormant_obligations_met,
)


# --- RX-01: Negation-aware, word-bounded RISK_CATALOG escalation ---


def test_rx01_negated_chest_pain_and_sob_does_not_escalate():
    msg = "Lower back pain, no chest pain or shortness of breath"
    cl = build_clinical_checklist(msg)
    assert not any(it.source == "safety_phrase" for it in cl.items)
    assert hits_for_clinical_path(cl, msg) == []

    # Even if GliNER emits a stripped span, message context prevents false escalation.
    stripped_ner = ClinicalChecklist(
        items=[
            ChecklistItem(
                text="chest pain",
                kind="ner_entity",
                source="gliner",
                label="symptom",
            ),
            ChecklistItem(
                text="shortness of breath",
                kind="ner_entity",
                source="gliner",
                label="symptom",
            ),
        ]
    )
    assert hits_for_clinical_path(stripped_ner, msg) == []

    graph = build_chat_graph()
    out = graph.invoke(
        {"session_id": "rx01-negated", "messages": [HumanMessage(content=msg)]},
        {"configurable": {"thread_id": "rx01-negated"}},
    )
    assert out.get("risk_hits") == []
    assert out.get("escalated") is False


def test_rx01_affirmed_mixed_and_word_bounded_hard_risks():
    graph = build_chat_graph()
    out = graph.invoke(
        {
            "session_id": "rx01-affirmed",
            "messages": [HumanMessage(content="I have chest pain and can't catch my breath")],
        },
        {"configurable": {"thread_id": "rx01-affirmed"}},
    )
    assert out.get("escalated") is True
    assert "chest_pain" in (out.get("risk_hits") or [])

    mixed = "no chest pain, actually severe shortness of breath"
    hits = hits_for_clinical_path(build_clinical_checklist(mixed), mixed)
    assert hits == ["respiratory_distress"]

    repeated = "not chest pain earlier, now chest pain"
    rep_cl = build_clinical_checklist(repeated)
    assert any(it.source == "safety_phrase" and it.label == "chest_pain" for it in rep_cl.items)
    assert hits_for_clinical_path(rep_cl, repeated) == ["chest_pain"]

    # Word boundary: "painting" must never trigger "panting".
    paint = "I was painting the ceiling and strained my lower back"
    assert hits_for_clinical_path(build_clinical_checklist(paint), paint) == []

    # Screening denial vs affirmed self-harm.
    denial = "no thoughts of suicide or self-harm"
    assert hits_for_clinical_path(build_clinical_checklist(denial), denial) == []
    affirmed_sh = "I feel hopeless and am thinking about suicide"
    assert "suicide_self_harm" in hits_for_clinical_path(
        build_clinical_checklist(affirmed_sh), affirmed_sh
    )


# --- RX-02: Stopword-filtered, word-bounded _question_matches_factor ---


def test_rx02_stopword_questions_rejected_and_real_factor_asks_accepted():
    pt_spec = get_factor_question_spec("Point tenderness")
    assert pt_spec is not None
    assert _question_matches_factor("How severe is your low back pain?", pt_spec) is False
    assert (
        _question_matches_factor(
            "What specifically tends to make your low back pain feel worse?", pt_spec
        )
        is False
    )
    assert (
        _question_matches_factor("Do you have pain in that small area of your back?", pt_spec)
        is False
    )
    assert (
        _question_matches_factor("Have you noticed a hotspot in the wifi room?", pt_spec)
        is False
    )
    assert (
        _question_matches_factor("Is there a tender spot when you press on your spine?", pt_spec)
        is True
    )

    ont = load_ontology()
    for factor in ont.all_factors:
        spec = ont.get_factor_question_spec(factor)
        if spec and spec.askable:
            assert _question_matches_factor(spec.fallback, spec), f"Fallback failed for {factor}"


# --- RX-03 & OR-02: Qualified Abdominal pain aliases, multi-word \b, & Pain relieved by rest ---


def test_rx03_posture_stomach_and_belly_do_not_affirm_abdominal_pain():
    for msg in ("I sleep on my stomach", "lying on my belly helps", "lying flat on my abdomen"):
        matches = match_turn_to_factors(
            prior_checklist=[],
            current_checklist=[
                ChecklistItem(id="1", text=msg, kind="palliative", source="slot_answer", label="palliative")
            ],
            source_message=msg,
        )
        states = merge_factor_states({}, matches)
        assert "Abdominal pain" not in affirmed_factor_names(matches), msg
        assert states.get("Abdominal pain") != "affirmed", msg
        neighbours = eligible_neighbour_factors(states, matched_factors=affirmed_factor_names(matches))
        assert "Family history of AAA" not in neighbours, msg

    for symptom_msg in (
        "I also have stomach pain",
        "bad belly ache since yesterday",
        "pain in my abdomen",
        "pulsing in my stomach",
        "abdominal discomfort",
        "stomach cramp",
    ):
        matches = match_checklist_to_factors(
            [ChecklistItem(text=symptom_msg, kind="symptom", source="gliner", label="symptom")],
            source_message=symptom_msg,
        )
        assert matches[0].factor_name == "Abdominal pain", symptom_msg
        assert matches[0].polarity == "affirmed", symptom_msg


def test_rx03_multiword_alias_word_boundaries():
    # Multi-word alias "red calf" must not match inside "bored calfx".
    matches = match_checklist_to_factors(
        [ChecklistItem(text="bored calfx", kind="other", source="pattern", label="")]
    )
    assert matches[0].factor_name is None


def test_or02_palliative_rest_maps_to_pain_relieved_by_rest():
    items = [
        ChecklistItem(text="rest", kind="palliative", source="enricher", label="rest"),
    ]
    matches = match_checklist_to_factors(items)
    assert len(matches) == 1
    assert matches[0].factor_name == "Pain relieved by rest"
    assert matches[0].factor_name != "Constant pain"
    audit = build_factor_matching_audit(matches)
    assert not any(g["code"] == "suspect_blind_kind_map" for g in audit["gaps"])


# --- RX-04: Negation-gated encoder patterns, cleaner _PROVOC, & deduplicated age regex ---


def test_rx04_negation_gated_encoder_and_negative_comorbidity_closures():
    cl = build_clinical_checklist("no diabetes, not sharp pain, not severe, not worse with walking, not relieved by rest")
    texts_by_kind = {(it.kind, it.text.casefold()) for it in cl.items}
    assert ("comorbidity", "diabetes") not in texts_by_kind
    assert ("symptom_quality", "sharp") not in texts_by_kind
    assert ("severity", "severe") not in texts_by_kind
    assert not any(it.kind == "provocative" for it in cl.items)
    assert not any(it.kind == "palliative" for it in cl.items)

    for healthy_msg in (
        "I have no other medical conditions.",
        "No medical history.",
        "I am 42 and otherwise healthy.",
    ):
        hcl = build_clinical_checklist(healthy_msg)
        comorbs = [it.text.casefold() for it in hcl.items if it.kind == "comorbidity"]
        assert comorbs == ["none"], healthy_msg


def test_rx04_provoc_ignores_bare_time_of_day_and_age_patterns_deduped():
    for msg in ("It started first thing this morning.", "I sit at a desk during the day."):
        cl = build_clinical_checklist(msg)
        assert not any(it.kind == "provocative" for it in cl.items), msg

    worse_morning = build_clinical_checklist("Pain is worse first thing in the morning.")
    assert any(it.kind == "provocative" for it in worse_morning.items)

    pattern_strings = [p.pattern for p in _AGE_VALUE_PATTERNS]
    assert r"\b(\d{1,3})\s*years?\s+old\b" not in pattern_strings
    assert len(pattern_strings) == len(set(pattern_strings))


# --- OR-04: Multi-occurrence clause-aware span mapping & same-turn denial precedence ---


def test_or04_clause_aware_multi_occurrence_mapping_and_synonym_boundaries():
    # Exact zero-width polarity contract preserved for route_chart.supported_polarity.
    assert polarity_for_span("no saddle anaesthesia", 0, 0) == "affirmed"
    assert supported_polarity("no", "Saddle anaesthesia") is None
    assert supported_polarity("no saddle anaesthesia", "Saddle anaesthesia") == "denied"

    msg = "no leg pain, just severe back pain"
    ctx_leg, s_leg, e_leg = map_span_into_message("leg pain", 0, 8, msg)
    assert polarity_for_span(ctx_leg, s_leg, e_leg) == "denied"
    ctx_back, s_back, e_back = map_span_into_message("back pain", 0, 9, msg)
    assert polarity_for_span(ctx_back, s_back, e_back) == "affirmed"
    ctx_pain, s_pain, e_pain = map_span_into_message("pain", 0, 4, msg)
    assert polarity_for_span(ctx_pain, s_pain, e_pain) == "affirmed"

    neuro_msg = "no numbness in my leg, just severe back pain"
    cl = build_clinical_checklist(neuro_msg)
    turn_matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=cl.items,
        source_message=neuro_msg,
    )
    states = merge_factor_states({}, turn_matches)
    assert states.get("Neuro sensory deficit") == "denied"
    assert states.get("Severe pain") == "affirmed"

    spec_nsd = get_factor_question_spec("Neuro sensory deficit")
    assert spec_nsd is not None
    assert (
        polarity_for_factor_reply("not numb leg earlier, actually numb leg now", spec_nsd)
        == "affirmed"
    )

    # Short synonyms ("RA", "OA") must respect word boundaries.
    spec_ra = get_factor_question_spec("Rheumatoid arthritis")
    spec_oa = get_factor_question_spec("Osteoarthritis")
    assert spec_ra is not None and spec_oa is not None
    assert _synonym_span("radiating pain in my lower back", spec_ra) is None
    assert _synonym_span("heavy load at work", spec_oa) is None


def test_or04_same_turn_denial_beats_unanchored_fragment_affirm():
    msg = "I have no sweating at night"
    # Simulate an unanchored normalized entity fragment ("night sweats" is not verbatim in msg).
    deltas = [
        ChecklistItem(
            id="frag-1",
            text="night sweats",
            kind="symptom",
            source="gliner",
            label="symptom",
        )
    ]
    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=deltas,
        source_message=msg,
    )
    states = merge_factor_states({}, matches)
    assert "Night sweats" not in affirmed_factor_names(matches)
    assert states.get("Night sweats") == "denied"


# --- RX-05 & LT-04: Sentence splitting, empathic If opener, cached regexes, Chroma lexical score ---


def test_rx05_empathic_if_opener_passes_urgent_and_routine_wording_checks():
    urgent_brief = {
        "minimum_triage_level": "urgent_care",
        "primary_condition": "Fracture",
        "matched_factors": ["Recent trauma"],
    }
    single_sentence = (
        "If this has been bothering you all week, please visit an urgent care clinic today."
    )
    assert advice_failures(single_sentence, brief=urgent_brief, intake_summary="") == []

    multi_sentence = (
        "If this has been bothering you all week, that sounds frustrating. "
        "Please visit an urgent care clinic today. "
        "If you become weak or develop bladder changes, go to the emergency department."
    )
    assert advice_failures(multi_sentence, brief=urgent_brief, intake_summary="") == []

    routine_brief = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    routine_text = (
        "If you have been dealing with this stiffness since yesterday, this fits routine care. "
        "If you become weak or bladder or bowel control changes, go to the emergency department."
    )
    assert advice_failures(routine_text, brief=routine_brief, intake_summary="") == []


def test_rx05_abbreviation_safe_sentence_splitting(monkeypatch):
    monkeypatch.setattr(settings, "sat_splitter_load", False)
    text = (
        "Please see a clinician (e.g. Dr. Smith, Mr. Lee, Mrs. Patel, or Ms. Kim) today. "
        "Pain is mod. severe vs. yesterday, approx. 6/10, i.e. dull ache, stiffness, etc. in the back."
    )
    sents = _sentences(text)
    assert len(sents) == 2
    spans = split_idea_spans(text)
    assert len(spans) == 2


def test_lt04_chroma_lexical_stopwords_excluded_and_scored_below_dense(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", True)
    noisy_items = [
        ChecklistItem(text="male", kind="demographic", source="pattern", label="sex"),
        ChecklistItem(text="none", kind="comorbidity", source="pattern", label="comorbidity"),
        ChecklistItem(text="aching", kind="symptom_quality", source="pattern", label="symptom_quality"),
        ChecklistItem(text="low back pain", kind="ner_entity", source="gliner", label="symptom"),
        ChecklistItem(text="two weeks", kind="duration", source="pattern", label="duration"),
    ]
    pats = _checklist_search_patterns(noisy_items)
    for bad in ("male", "female", "none", "back", "lower", "pain", "aching", "weeks"):
        assert not any(p.search(bad) for p in pats), f"Stopword {bad!r} leaked into lexical patterns"

    import app.services.rag.chunk_retrieval as cr

    invalidate_lexical_doc_index()
    cr._LEXICAL_DOC_INDEX = {
        "red_flags": (
            _IndexedDoc(
                chunk_id="r_1",
                source="manual",
                text="Saddle numbness and urinary retention suggest cauda equina compression.",
                sub_collection="red_flags",
            ),
        ),
        "clinical_guidelines": (),
    }
    try:
        one_hit = match_checklist_to_chroma_chunks(
            [ChecklistItem(text="retention", kind="symptom", source="gliner", label="symptom")]
        )
        assert len(one_hit) == 1
        assert one_hit[0].score == 0.50

        multi_hit = match_checklist_to_chroma_chunks(
            [
                ChecklistItem(
                    text="saddle numbness urinary retention compression",
                    kind="symptom",
                    source="gliner",
                    label="symptom",
                )
            ]
        )
        assert len(multi_hit) == 1
        assert multi_hit[0].score == 0.65
    finally:
        invalidate_lexical_doc_index()

    from app.services.wording_checks import _compiled_label_patterns, _contained_labels

    _compiled_label_patterns.cache_clear()
    sample_labels = ("Saddle anaesthesia", "Fracture", "Diabetes")
    assert _contained_labels("No Diabetes or Fracture.", sample_labels) == ["Fracture", "Diabetes"]
    assert _contained_labels("Checking Saddle anaesthesia.", sample_labels) == ["Saddle anaesthesia"]
    assert _compiled_label_patterns.cache_info().hits >= 1


# --- OR-05: Copy typos ---


def test_or05_copy_typos_fixed():
    sex_q = question_template("sex")
    assert "biological sex" in sex_q
    assert "biologicalsex" not in sex_q

    assert "diagnosis. If" in DORMANT_REPLY
    assert "diagnosis.If" not in DORMANT_REPLY
    assert dormant_obligations_met(DORMANT_REPLY)
