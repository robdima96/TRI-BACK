from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.orchestrator.intake_models import CoverageReport, SlotName, SymptomInstance
from app.schemas import ChecklistItemDump, Evidence

# Checklist key tuple persisted in symptom_slot_assignments (text, kind, source, label).
ChecklistKeyTuple = tuple[str, str, str, str]


# single shared state object that every node in the graph reads from and writes to
class ChatState(TypedDict):
    session_id: str
    # Stamped on first ingest; later turns keep this even if the request differs.
    triage_profile_id: NotRequired[str]
    # Incoming request id (not persisted as the session contract).
    requested_triage_profile_id: NotRequired[str]
    # Stamped on first ingest from the request or TRI_BACK_DISPOSITION_MODE.
    # Later turns keep this even if the request omits it.
    disposition_mode: NotRequired[str]
    # Incoming request value (not the session contract).
    requested_disposition_mode: NotRequired[str]
    # Stamped on first ingest from the request or TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS.
    bundle_red_flag_neighbourhoods: NotRequired[bool]
    requested_bundle_red_flag_neighbourhoods: NotRequired[bool | None]
    # First-class chat transcript; add_messages merges incremental updates per turn.
    messages: Annotated[list[AnyMessage], add_messages]
    # Latest raw user text (set in preprocess from trailing HumanMessage).
    message: str
    message_normalized: str
    # Orchestrator checklist history (encoder + pattern/NER extraction)
    clinical_checklist: list[ChecklistItemDump]
    # Per-turn pattern / GliNER / safety / LLM extraction snapshots
    extraction_history: NotRequired[list[dict]]
    # Transient per-turn fields (set in encode_input, consumed in enrich_checklist)
    turn_start_checklist: NotRequired[list[ChecklistItemDump]]
    turn_start_factor_states: NotRequired[dict[str, str]]
    encoder_turn_items: NotRequired[list[ChecklistItemDump]]
    # GliNER spans held off the checklist until the enricher accepts or denies them.
    suggested_spans: NotRequired[list[dict]]
    # Named policy ids from :data:`app.services.policy.RISK_CATALOG`
    risk_hits: list[str]
    encoder_entities: list[dict[str, str]]
    encoder_pooled_embedding: list[float]
    evidence: list[Evidence]
    draft_response: str
    final_response: str
    escalated: bool
    safety_reason: str | None
    # Set when draft_response is the non-clinical generator system-failure copy.
    generator_failed: NotRequired[bool]
    generator_failure_kind: NotRequired[str | None]
    # True only on the canned post-disposition reply this turn (not the
    # disposition turn that first set session_phase=dormant).
    canned_dormant: NotRequired[bool]
    # True on the fixed pre-disposition "anything else?" turn.
    closing_prompt: NotRequired[bool]
    # Set by that turn; cleared when symptoms change or the recommendation is issued.
    awaiting_closing_symptoms: NotRequired[bool]

    # --- conversational intake (coverage + question loop) ---
    symptom_instances: NotRequired[list[SymptomInstance]]
    comorbidities_acknowledged: NotRequired[bool]
    coverage: NotRequired[CoverageReport]
    symptom_slot_assignments: NotRequired[dict[str, dict[str, list[ChecklistKeyTuple]]]]
    question_mode: NotRequired[bool]
    next_question: NotRequired[str | None]
    question_reason: NotRequired[str | None]
    questions_asked: NotRequired[int]
    last_asked_slot: NotRequired[SlotName | None]
    slot_being_asked: NotRequired[SlotName | None]
    # Multi-slot symptom bubble. Singular slot_being_asked stays the first slot.
    slots_being_asked: NotRequired[list[str]]
    last_asked_slots: NotRequired[list[str]]
    # Chief complaint whose display name was new on this coverage pass.
    newly_elicited_symptom_id: NotRequired[str | None]
    # Topic-mode audit: suggestion list, ordering, pick, accept or fallback.
    topic_choice: NotRequired[dict | None]
    # intake until a disposition/escalation is issued; then dormant until symptoms change.
    session_phase: NotRequired[str]
    symptoms_changed: NotRequired[bool]
    # Canonical Factor name last asked (parallel to last_asked_slot). None on slot turns.
    asked_factor: NotRequired[str | None]
    # Multi-factor condition neighbourhood bundle (singular asked_factor stays first item).
    asked_factors: NotRequired[list[str]]
    asked_bundle_condition: NotRequired[str | None]
    # Newly opened red-flag condition -> seed factor name awaiting a bundle turn.
    pending_condition_bundles: NotRequired[dict[str, str]]
    # Red-flag conditions whose neighbourhood bundle has already been asked/resolved.
    bundled_conditions: NotRequired[list[str]]
    # Coherence guard: previous ranker topic + tier (survives question turns).
    last_rank_topic: NotRequired[str | None]
    last_rank_tier: NotRequired[int | None]
    # Test/debug hook: force the next question to be this Factor (consumed once).
    force_factor_ask: NotRequired[str | None]

    # --- graph traversal (local v1 CSV) ---
    chunk_matches: NotRequired[list[dict[str, str | float]]]
    graph_traversal: NotRequired[dict | None]
    # Arm-3 View B: planner slice on question turns; finalize overwrites with
    # the accumulated interview path at disposition. Separate from
    # graph_traversal so neither field clobbers the other.
    intake_traversal: NotRequired[dict | None]
    matched_factors: NotRequired[list[str]]
    # Canonical Factor name -> unknown|affirmed|denied. Absent key == unknown.
    # Separate from ChecklistItem so denied/affirmed rows do not collide on
    # content_dedupe_key. Denied factors must not appear in matched_factors.
    factor_states: NotRequired[dict[str, str]]
    # Post-encode speech-act split (polarity / statement / question spans).
    utterance_analysis: NotRequired[dict]
    # Graph-grounded prefix prepended to the planner's next question.
    patient_question_brief: NotRequired[str | None]
    # Per-turn intake enricher judgment of the last asked floor slot.
    slot_reply: NotRequired[str | None]
    # Deprecated legacy acknowledgement key (kept None; route Step 2 owns acknowledgements).
    intake_ack: NotRequired[str | None]
    # Sticky True once the LLM enricher has run in this session so unconfirmed GliNER
    # attribute spans cannot close floor slots.
    enricher_ran: NotRequired[bool]
    candidate_conditions: NotRequired[list[str]]
    traversed_chunk_ids: NotRequired[list[str]]
    # Per-item factor matcher decisions + coverage gaps (also nested under graph_traversal).
    factor_matching_audit: NotRequired[dict | None]
    # Audit trail for the agentic disposition path (TRI_BACK_DISPOSITION_MODE=agentic)
    agent_trace: NotRequired[dict | None]
    # Authoritative graph rank + factor provenance for disposition generation.
    disposition_brief: NotRequired[dict | None]
    # Slice 1c advice check for this turn. Not a ChatResponse field.
    wording_check: NotRequired[dict | None]
    # Read-only chart rebuilt each turn from coverage and factor states.
    # A stored packet is not the current chart; resume rebuilds it.
    checklist_notes: NotRequired[str | None]
