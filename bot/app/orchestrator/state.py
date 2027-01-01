from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.orchestrator.intake_models import CoverageReport
from app.schemas import ChecklistItemDump, Evidence


# Single shared state object read and written by every node in the TRI-BACK LangGraph (including amie_llm_reply and free_llm_reply).
class ChatState(TypedDict):
    session_id: str
    # Stamped on first preprocess; later turns keep these even if the request differs.
    triage_profile_id: NotRequired[str]
    requested_triage_profile_id: NotRequired[str]
    disposition_mode: NotRequired[str]
    requested_disposition_mode: NotRequired[str]
    bundle_red_flag_neighbourhoods: NotRequired[bool]
    requested_bundle_red_flag_neighbourhoods: NotRequired[bool | None]
    ablation_toggles: NotRequired[dict[str, Any]]

    # First-class chat transcript; add_messages merges incremental updates per turn.
    messages: Annotated[list[AnyMessage], add_messages]
    # Latest raw user text (set in preprocess from trailing HumanMessage).
    message: str
    message_normalized: str

    # Persistent clinical chart and extraction audit history.
    clinical_checklist: list[ChecklistItemDump]
    extraction_history: NotRequired[list[dict]]
    turn_extraction: NotRequired[dict | None]
    turn_start_checklist: NotRequired[list[ChecklistItemDump]]
    turn_start_factor_states: NotRequired[dict[str, str]]

    # Optional advisory hints from config-toggled local encoders (never auto-committed).
    suggested_spans: NotRequired[list[dict]]
    utterance_analysis: NotRequired[dict]

    # Named policy ids from :data:`app.services.policy.RISK_CATALOG`.
    risk_hits: list[str]
    evidence: list[Evidence]
    draft_response: str
    final_response: str
    escalated: bool
    safety_reason: str | None

    # Set when response is the non-clinical generator system-failure copy.
    generator_failed: NotRequired[bool]
    generator_failure_kind: NotRequired[str | None]

    # True only on the canned post-disposition reply this turn (not the
    # disposition turn that first set session_phase=dormant).
    canned_dormant: NotRequired[bool]
    # True on the fixed pre-disposition "anything else?" turn.
    closing_prompt: NotRequired[bool]
    closing_prompt_offered: NotRequired[bool]
    # Set by the closing prompt turn; cleared when symptoms change or advice is issued.
    awaiting_closing_symptoms: NotRequired[bool]
    # Already-railed close saved when the canned prompt is offered. Cleared only
    # when a real advise is issued or a hard-risk escalation closes the session.
    pending_disposition: NotRequired[dict | None]

    # --- KG-native AMIE state board & reasoning outputs ---
    kg_board: NotRequired[dict]
    opened_neighborhoods: NotRequired[list[str]]
    consultation_phase: NotRequired[str]
    patient_question: NotRequired[str | None]
    analyze_thought: NotRequired[str]

    # --- conversational intake & session pacing ---
    coverage: NotRequired[CoverageReport]
    question_mode: NotRequired[bool]
    question_reason: NotRequired[str | None]
    questions_asked: NotRequired[int]
    slots_being_asked: NotRequired[list[str]]
    # intake until a disposition/escalation is issued; then dormant until symptoms change.
    session_phase: NotRequired[str]
    symptoms_changed: NotRequired[bool]
    # Canonical Factor name(s) last asked.
    asked_factors: NotRequired[list[str]]
    asked_bundle_condition: NotRequired[str | None]

    # --- graph traversal, provenance & audit histories ---
    chunk_matches: NotRequired[list[dict[str, str | float]]]
    graph_traversal: NotRequired[dict | None]
    matched_factors: NotRequired[list[str]]
    # Canonical Factor name -> unknown|affirmed|denied. Absent key == unknown.
    factor_states: NotRequired[dict[str, str]]
    candidate_conditions: NotRequired[list[str]]
    traversed_chunk_ids: NotRequired[list[str]]
    factor_matching_audit: NotRequired[dict | None]
    agent_trace: NotRequired[dict | None]
    disposition_brief: NotRequired[dict | None]
    reasoning_steps: NotRequired[list[dict[str, str]]]
    wording_check: NotRequired[dict | None]
    disposition_history: NotRequired[list[dict]]
    intake_history: NotRequired[list[dict]]
