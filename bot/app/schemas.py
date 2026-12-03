from pydantic import BaseModel, Field

# Pydantic BaseModel classes that describe the expected data shape of API requests and responses

# ChecklistItem.model_dump() — strings, bools, and optional span offsets.
ChecklistItemDump = dict[str, str | bool | int | None]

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


class EncoderEntity(BaseModel):
    text: str
    label: str


class ChecklistItem(BaseModel):
    """One structured finding from the encoder / extraction stack (orchestrator history)."""

    text: str
    kind: str
    # pattern | gliner | safety_phrase | llm | enricher | slot_answer | ...
    source: str
    # optional: NER label, risk id, or pattern label (demographic, duration, comorbidity, ...)
    label: str = ""
    # Stable row id (assigned once; preserved across modify). Empty until ensured.
    id: str = ""
    # True once LLM enrichment successfully adds or modifies this row.
    confirmed: bool = False
    # Patient's original words when ``text`` was rewritten to an English chart fact.
    verbatim: str = ""
    # Semicolon-separated canonical KG factor names. Omitted from dumps when blank.
    kg_factors: str = ""
    # Character offsets into the user message. Omitted from dumps when unset.
    start: int | None = None
    end: int | None = None

    def model_dump(self, *args, **kwargs):  # type: ignore[override]
        kwargs.setdefault("exclude_none", True)
        dumped = super().model_dump(*args, **kwargs)
        if not str(dumped.get("kg_factors") or "").strip():
            dumped.pop("kg_factors", None)
        return dumped


class ClinicalChecklist(BaseModel):
    items: list[ChecklistItem] = Field(default_factory=list)


class EncoderOutput(BaseModel):
    """Encoder output; ``pooled_embedding`` is the full-message vector for RAG when populated."""

    entities: list[EncoderEntity] = Field(default_factory=list)
    pooled_embedding: list[float] = Field(default_factory=list)
    checklist: ClinicalChecklist = Field(default_factory=ClinicalChecklist)


class ChatRequest(BaseModel):
    session_id: str
    message: str
    # First turn stamps this on ChatState; later turns are ignored.
    # Future body-area UI can pass a registered id (default: low_back).
    triage_profile_id: str = "low_back"
    # First turn stamps this on ChatState; later turns are ignored.
    # None uses TRI_BACK_DISPOSITION_MODE (deterministic, agentic, or bayesian).
    disposition_mode: str | None = None
    # First turn stamps this on ChatState; later turns are ignored.
    # None uses TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS.
    bundle_red_flag_neighbourhoods: bool | None = None


class UsageTotals(BaseModel):
    """Vertex tokens accumulated for one session. Absent when the backend is local."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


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
    intake_traversal: dict | None = None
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
    agent_triage_reason: str = ""
    question_reason: str = ""
    # Running Vertex total for this session. Null when no API usage was recorded.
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
