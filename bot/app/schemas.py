from pydantic import BaseModel, Field

from app.domains.registry import DEFAULT_DOMAIN_ID

# Canonical patient-facing triage disposition actions shared across disposition_brief,
# wording_checks, and the Bayesian route seam.
ALLOWED_DISPOSITION_ACTIONS: frozenset[str] = frozenset(
    {"routine_care", "urgent_care", "emergency_care"}
)

# ChecklistItem.model_dump() — strings and bools.
ChecklistItemDump = dict[str, str | bool | None]


class Evidence(BaseModel):
    source: str
    snippet: str
    score: float = Field(ge=0.0, le=1.0)
    chunk_id: str | None = None


class ChunkMatch(BaseModel):
    chunk_id: str
    source: str
    snippet: str
    score: float = Field(ge=0.0, le=1.0)
    sub_collection: str = "red_flags"


class ChecklistItem(BaseModel):
    """One structured clinical finding recorded on ``clinical_checklist``."""

    text: str
    kind: str
    # profile | llm | gliner | safety_phrase
    source: str
    # Canonical HPI slot name, NER label, or risk id.
    label: str = ""
    # Stable row id (assigned once; preserved across modify). Empty until ensured.
    id: str = ""
    # True once LLM extraction confirms this row.
    confirmed: bool = False
    # Patient's original words when ``text`` was rewritten to an English chart fact.
    verbatim: str = ""
    # Semicolon-separated canonical KG factor names. Omitted from dumps when blank.
    kg_factors: str = ""

    def model_dump(self, *args, **kwargs):  # type: ignore[override]
        kwargs.setdefault("exclude_none", True)
        dumped = super().model_dump(*args, **kwargs)
        if not str(dumped.get("kg_factors") or "").strip():
            dumped.pop("kg_factors", None)
        return dumped


class ClinicalChecklist(BaseModel):
    items: list[ChecklistItem] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str
    message: str
    # First turn stamps this on ChatState; later turns are ignored.
    # Future body-area UI can pass a registered id (default: low_back).
    triage_profile_id: str = DEFAULT_DOMAIN_ID
    # First turn stamps this on ChatState; later turns are ignored.
    # None uses TRI_BACK_DISPOSITION_MODE (amie_kg, bayesian, amie_llm, or free_llm; legacy alias: llm -> amie_kg).
    disposition_mode: str | None = None
    # First turn stamps this on ChatState; later turns are ignored.
    # None uses TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS.
    bundle_red_flag_neighbourhoods: bool | None = None


class UsageTotals(BaseModel):
    """Generator tokens and tokenizer-invariant counters accumulated for one session."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    prompt_chars: int = 0
    output_chars: int = 0


class ChatResponse(BaseModel):
    session_id: str
    response: str
    citations: list[Evidence]
    escalated: bool
    safety_reason: str | None = None
    # UI: gathering information (one intake question) vs recommendation (disposition path).
    question_mode: bool = False
    questions_asked: int = 0
    coverage_ready: bool = False
    # This turn is the clinical recommendation. Hard-risk, questions, and
    # the later canned reply stay false so clients do not treat them as advice.
    disposition_turn: bool = False
    # Fixed pre-close prompt. Not a recommendation, so Arm 1 must not trim it.
    closing_prompt: bool = False
    graph_traversal: dict | None = None
    reasoning_steps: list[dict[str, str]] = Field(default_factory=list)
    matched_factors: list[str] = Field(default_factory=list)
    candidate_conditions: list[str] = Field(default_factory=list)
    traversed_chunk_ids: list[str] = Field(default_factory=list)
    factor_matching_audit: dict | None = None
    clinical_checklist: list[dict] = Field(default_factory=list)
    extraction_history: list[dict] = Field(default_factory=list)
    turn_extraction: dict | None = None
    # Set only on the disposition turn, from the brief that chose triage.
    # Empty on questions, the closing prompt, and hard-risk turns.
    primary_condition: str = ""
    triage_level: str = ""
    graph_minimum_triage_level: str = ""
    agent_triage_level: str = ""
    triage_escalated_by_agent: bool = False
    agent_below_floor_clamped: bool = False
    agent_triage_reason: str = ""
    question_reason: str = ""
    turn_interventions: list[str] = Field(default_factory=list)
    generator_backend: str = ""
    generator_model: str = ""
    disposition_mode: str = ""
    graph_version: str = ""
    effective_temperature: float | None = None
    temperature_sent: bool = False
    thinking_config: str = ""
    effective_schema_mode: str = ""
    generator_seed: int | None = None
    # Running API token total for this session. Null when no API usage was recorded.
    usage: UsageTotals | None = None


class RephraseRequest(BaseModel):
    session_id: str
    message_id: str


class RephraseResponse(BaseModel):
    session_id: str
    message_id: str
    response: str
    questions_asked: int = 0
    question_mode: bool = True
    rephrased: bool = True
