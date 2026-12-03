import os
from pathlib import Path

from pydantic import BaseModel

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def env_candidates(name: str) -> tuple[str, ...]:
    return (name,)


def env_lookup(name: str) -> str | None:
    """First non-empty value among ``env_candidates(name)``."""
    for key in env_candidates(name):
        raw = os.environ.get(key)
        if raw is not None and raw.strip() != "":
            return raw.strip()
    return None


def _env_bool(name: str, default: bool = False) -> bool:
    v = (env_lookup(name) or "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def _env_str(name: str, default: str | None = None) -> str | None:
    v = env_lookup(name)
    return v if v else default


def _env_float(name: str, default: float) -> float:
    v = env_lookup(name)
    if not v:
        return default
    return float(v)


def _env_int(name: str, default: int) -> int:
    v = env_lookup(name)
    if not v:
        return default
    return int(v)


def _first_existing(*paths: str) -> str:
    """Prefer a path that exists on disk; otherwise return the first (documented) default."""
    for p in paths:
        if p and Path(p).exists():
            return p
    return paths[0]


# Span NER (GliNER zero-shot) and RAG embeddings use different local model dirs.
DEFAULT_GLINER_MODEL_DIR = _first_existing(
    r"E:\TRI-BACK\GliNER-BioMed",
)
DEFAULT_QUERY_CLASSIFIER_DIR = _first_existing(
    r"E:\TRI-BACK\miniBERT_query_classifier",
)
DEFAULT_SAT_SPLITTER_DIR = _first_existing(
    r"E:\TRI-BACK\sat-3l-sm",
)
DEFAULT_RAG_EMBEDDING_MODEL_DIR = _first_existing(
    r"E:\TRI-BACK\Clinical_sBERT",
)
DEFAULT_GENERATOR_MODEL_DIR = _first_existing(
    r"E:\TRI-BACK\Mistral7Binstruct",
)
DEFAULT_GENERATOR_BACKEND = "local"
DEFAULT_LOCAL_MODEL_LABEL = "mistral-local"
DEFAULT_VERTEX_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VERTEX_LOCATION = "us"


def _normalize_generator_backend(raw: str | None) -> str:
    value = (raw or DEFAULT_GENERATOR_BACKEND).strip().lower()
    aliases = {
        "mistral": "local",
        "hf": "local",
        "huggingface": "local",
        "gemini": "vertex",
        "google": "vertex",
        "gcp": "vertex",
    }
    normalized = aliases.get(value, value)
    if normalized not in ("local", "vertex"):
        raise ValueError(
            f"unsupported TRI_BACK_GENERATOR_BACKEND: {raw!r} "
            "(supported: local, vertex)"
        )
    return normalized


DEFAULT_DISPOSITION_MODE = "deterministic"
DEFAULT_GRAPH_INFERENCE = "heuristic"


def _normalize_disposition_mode(raw: str | None) -> str:
    """Disposition reasoning mode inside ``route``: heuristic traversal or Bayesian route.

    ``bayesian`` orders factor questions and builds the disposition brief.
    It is not an alias of ``TRI_BACK_GRAPH_INFERENCE``.
    """
    value = (raw or DEFAULT_DISPOSITION_MODE).strip().lower()
    aliases = {
        "det": "deterministic",
        "default": "deterministic",
        "graph": "deterministic",
        # Legacy archived sessions and eval configs stamped "agentic"; map cleanly to "deterministic".
        "agentic": "deterministic",
        "agent": "deterministic",
        "agentic_graph_rag": "deterministic",
        "bn": "bayesian",
        "probabilistic": "bayesian",
    }
    normalized = aliases.get(value, value)
    if normalized not in ("deterministic", "bayesian"):
        raise ValueError(
            f"unsupported TRI_BACK_DISPOSITION_MODE: {raw!r} "
            "(supported: deterministic, bayesian)"
        )
    return normalized


def bind_disposition_mode(state: dict) -> str:
    """Stamp ``disposition_mode`` on the first turn; later turns keep it.

    An optional request field wins on the first turn. Otherwise the env
    default is used. A later request cannot change the stamp.
    """
    existing = str(state.get("disposition_mode") or "").strip()
    if existing:
        mode = _normalize_disposition_mode(existing)
        state["disposition_mode"] = mode
        return mode
    requested = str(state.get("requested_disposition_mode") or "").strip()
    mode = _normalize_disposition_mode(requested or settings.disposition_mode)
    state["disposition_mode"] = mode
    return mode


def bind_bundle_red_flag_neighbourhoods(state: dict) -> bool:
    """Stamp ``bundle_red_flag_neighbourhoods`` on the first turn; later turns keep it."""
    existing = state.get("bundle_red_flag_neighbourhoods")
    if isinstance(existing, bool):
        return existing
    requested = state.get("requested_bundle_red_flag_neighbourhoods")
    if isinstance(requested, bool):
        state["bundle_red_flag_neighbourhoods"] = requested
        return requested
    enabled = bool(settings.bundle_red_flag_neighbourhoods)
    state["bundle_red_flag_neighbourhoods"] = enabled
    return enabled


def bundle_red_flag_neighbourhoods_enabled(state: dict | None = None) -> bool:
    """Resolve effective red-flag condition neighbourhood bundling flag for ``state``."""
    if isinstance(state, dict):
        stamped = state.get("bundle_red_flag_neighbourhoods")
        if isinstance(stamped, bool):
            return stamped
    return bool(settings.bundle_red_flag_neighbourhoods)


def _normalize_graph_inference(raw: str | None) -> str:
    """Graph condition inference backend (Bayesian is a future skeleton)."""
    value = (raw or DEFAULT_GRAPH_INFERENCE).strip().lower()
    if value not in ("heuristic", "bayesian"):
        raise ValueError(
            f"unsupported TRI_BACK_GRAPH_INFERENCE: {raw!r} "
            "(supported: heuristic, bayesian)"
        )
    return value


class Settings(BaseModel):
    app_name: str = "TRI-BACK"
    app_version: str = "0.1.2"
    environment: str = "dev"
    encoder_max_length: int = 256
    # RAG ingest + query embeddings (Clinical_sBERT via sentence-transformers by default).
    encoder_model_dir: str = DEFAULT_RAG_EMBEDDING_MODEL_DIR
    rag_embedding_backend: str = "sentence_transformers"
    rag_embedding_normalize: bool = True
    generator_model_dir: str = DEFAULT_GENERATOR_MODEL_DIR
    # ``local`` (safetensors) or ``vertex`` (Gemini on Vertex AI).
    generator_backend: str = DEFAULT_GENERATOR_BACKEND
    generator_model: str = DEFAULT_VERTEX_MODEL
    vertex_project_id: str | None = None
    vertex_location: str = DEFAULT_VERTEX_LOCATION
    chroma_persist_path: str = "data/chroma"
    # Vector length for Chroma (probe Clinical_sBERT if unset; default 768 for common clinical SBERT).
    encoder_embedding_dim: int = 768
    rag_top_k: int = 3
    ner_load: bool = True
    gliner_model_dir: str = DEFAULT_GLINER_MODEL_DIR
    gliner_load: bool = True
    gliner_ner_threshold: float = 0.5
    query_classifier_dir: str = DEFAULT_QUERY_CLASSIFIER_DIR
    query_classifier_load: bool = True
    sat_splitter_dir: str = DEFAULT_SAT_SPLITTER_DIR
    sat_splitter_load: bool = True
    # Path 1: Clinical_sBERT + Chroma semantic search + checklist→chunk lexical match → generator evidence.
    rag_load: bool = True
    # Path 2: Local graph traversal (checklist→factors; optional chunk seeds when RAG enabled).
    graphrag_load: bool = True
    graph_backend: str = "local"
    # Clinical reasoner inside route: "deterministic" (heuristic graph scorer + 3-factor bar)
    # or "bayesian" (Bayesian network factor ordering + posterior brief).
    disposition_mode: str = DEFAULT_DISPOSITION_MODE
    # Legacy setting retained only as a harmless config field if referenced in older setups.
    agentic_max_steps: int = 6
    # Route-loop bounds. Printed nowhere and not shown in the study UI.
    route_max_graph_calls: int = 6
    route_max_matched_factor_calls: int = 1
    route_max_touched_condition_calls: int = 1
    route_max_factor_path_calls: int = 2
    route_max_condition_evidence_calls: int = 2
    route_max_brief_calls: int = 1
    route_max_checklist_write_calls: int = 1
    route_max_factors_per_path_call: int = 6
    route_max_paths_per_result: int = 12
    route_max_distinct_paths: int = 24
    route_max_model_calls: int = 9
    route_max_repair_calls: int = 1
    route_max_observation_chars: int = 1400
    route_max_notes_chars: int = 1200
    route_max_reply_chars: int = 1200
    route_history_turns: int = 4
    route_timeout_sec: int = 45
    # Condition scorer used by deterministic graph traversal only.
    # Independent of disposition_mode. ``bayesian`` here still fails closed.
    graph_inference: str = DEFAULT_GRAPH_INFERENCE
    # Reviewed Bayesian model file. Empty until a later loader patch.
    bayesian_model: str | None = None
    # Max intake questions per session before best-effort disposition.
    # Floor is ~9 slots; 20 leaves ~11 discretionary graph turns.
    max_questions: int = 20
    # Bundle newly opened red-flag condition neighbourhoods into a single multi-factor turn.
    # Set TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS=0 to revert to one-by-one factor questions.
    bundle_red_flag_neighbourhoods: bool = True
    # Test/debug: force the next intake question to this canonical Factor name.
    force_factor_ask: str | None = None
    session_store_dir: str = "data/sessions"
    # LangGraph SqliteSaver; thread_id maps to chat session_id.
    checkpoint_sqlite_path: str = "data/langgraph_checkpoints.sqlite"
    # Shared secret for study UI → bot chat calls.
    bot_api_key: str | None = None
    # When True, an empty bot_api_key is allowed (local and tests only).
    allow_open_api: bool = False
    # Sliding-window limits for POST /api/v1/chat (0 disables).
    chat_rate_limit: int = 60
    chat_rate_window_sec: int = 60


_GENERATOR_BACKEND = _normalize_generator_backend(
    _env_str("TRI_BACK_GENERATOR_BACKEND", DEFAULT_GENERATOR_BACKEND)
)

_DEFAULT_GENERATOR_MODEL = {
    "vertex": DEFAULT_VERTEX_MODEL,
    "local": DEFAULT_LOCAL_MODEL_LABEL,
}.get(_GENERATOR_BACKEND, DEFAULT_VERTEX_MODEL)

settings = Settings(
    encoder_max_length=int(_env_float("TRI_BACK_ENCODER_MAX_LENGTH", 256)),
    encoder_model_dir=_env_str("TRI_BACK_ENCODER_DIR", DEFAULT_RAG_EMBEDDING_MODEL_DIR)
    or DEFAULT_RAG_EMBEDDING_MODEL_DIR,
    rag_embedding_backend=_env_str("TRI_BACK_RAG_EMBEDDING_BACKEND", "sentence_transformers")
    or "sentence_transformers",
    rag_embedding_normalize=_env_bool("TRI_BACK_RAG_EMBEDDING_NORMALIZE", True),
    generator_model_dir=_env_str("TRI_BACK_GENERATOR_DIR", DEFAULT_GENERATOR_MODEL_DIR)
    or DEFAULT_GENERATOR_MODEL_DIR,
    generator_backend=_GENERATOR_BACKEND,
    generator_model=_env_str("TRI_BACK_GENERATOR_MODEL") or _DEFAULT_GENERATOR_MODEL,
    vertex_project_id=_env_str("TRI_BACK_VERTEX_PROJECT_ID"),
    vertex_location=_env_str("TRI_BACK_VERTEX_LOCATION", DEFAULT_VERTEX_LOCATION)
    or DEFAULT_VERTEX_LOCATION,
    chroma_persist_path=_env_str("TRI_BACK_CHROMA_PATH", "data/chroma") or "data/chroma",
    encoder_embedding_dim=_env_int("TRI_BACK_ENCODER_DIM", 768),
    rag_top_k=_env_int("TRI_BACK_RAG_TOP_K", 10),
    ner_load=_env_bool("TRI_BACK_LOAD_NER", True),
    gliner_model_dir=_env_str("TRI_BACK_GLINER_MODEL_DIR", DEFAULT_GLINER_MODEL_DIR)
    or DEFAULT_GLINER_MODEL_DIR,
    gliner_load=_env_bool("TRI_BACK_LOAD_GLINER", True),
    gliner_ner_threshold=_env_float(
        "TRI_BACK_GLINER_NER_THRESHOLD",
        _env_float("TRI_BACK_NER_SCORE_THRESHOLD", 0.5),
    ),
    query_classifier_dir=_env_str(
        "TRI_BACK_QUERY_CLASSIFIER_DIR", DEFAULT_QUERY_CLASSIFIER_DIR
    )
    or DEFAULT_QUERY_CLASSIFIER_DIR,
    query_classifier_load=_env_bool("TRI_BACK_LOAD_QUERY_CLASSIFIER", True),
    sat_splitter_dir=_env_str("TRI_BACK_SAT_SPLITTER_DIR", DEFAULT_SAT_SPLITTER_DIR)
    or DEFAULT_SAT_SPLITTER_DIR,
    sat_splitter_load=_env_bool("TRI_BACK_LOAD_SAT_SPLITTER", True),
    rag_load=_env_bool(
        "TRI_BACK_RAG",
        _env_bool("TRI_BACK_LOAD_RAG", True),
    ),
    graphrag_load=_env_bool(
        "TRI_BACK_GRAPH_RAG",
        _env_bool("TRI_BACK_LOAD_GRAPHRAG", True),
    ),
    graph_backend=_env_str("TRI_BACK_GRAPH_BACKEND", "local") or "local",
    disposition_mode=_normalize_disposition_mode(
        _env_str("TRI_BACK_DISPOSITION_MODE", DEFAULT_DISPOSITION_MODE)
    ),
    agentic_max_steps=_env_int("TRI_BACK_AGENTIC_MAX_STEPS", 6),
    route_max_graph_calls=_env_int("TRI_BACK_ROUTE_MAX_GRAPH_CALLS", 6),
    route_max_matched_factor_calls=_env_int("TRI_BACK_ROUTE_MAX_MATCHED_FACTOR_CALLS", 1),
    route_max_touched_condition_calls=_env_int(
        "TRI_BACK_ROUTE_MAX_TOUCHED_CONDITION_CALLS", 1
    ),
    route_max_factor_path_calls=_env_int("TRI_BACK_ROUTE_MAX_FACTOR_PATH_CALLS", 2),
    route_max_condition_evidence_calls=_env_int(
        "TRI_BACK_ROUTE_MAX_CONDITION_EVIDENCE_CALLS", 2
    ),
    route_max_brief_calls=_env_int("TRI_BACK_ROUTE_MAX_BRIEF_CALLS", 1),
    route_max_checklist_write_calls=_env_int("TRI_BACK_ROUTE_MAX_CHECKLIST_WRITE_CALLS", 1),
    route_max_factors_per_path_call=_env_int("TRI_BACK_ROUTE_MAX_FACTORS_PER_PATH_CALL", 6),
    route_max_paths_per_result=_env_int("TRI_BACK_ROUTE_MAX_PATHS_PER_RESULT", 12),
    route_max_distinct_paths=_env_int("TRI_BACK_ROUTE_MAX_DISTINCT_PATHS", 24),
    route_max_model_calls=_env_int("TRI_BACK_ROUTE_MAX_MODEL_CALLS", 9),
    route_max_repair_calls=_env_int("TRI_BACK_ROUTE_MAX_REPAIR_CALLS", 1),
    route_max_observation_chars=_env_int("TRI_BACK_ROUTE_MAX_OBSERVATION_CHARS", 1400),
    route_max_notes_chars=_env_int("TRI_BACK_ROUTE_MAX_NOTES_CHARS", 1200),
    route_max_reply_chars=_env_int("TRI_BACK_ROUTE_MAX_REPLY_CHARS", 1200),
    route_history_turns=_env_int("TRI_BACK_ROUTE_HISTORY_TURNS", 4),
    route_timeout_sec=_env_int("TRI_BACK_ROUTE_TIMEOUT_SEC", 45),
    graph_inference=_normalize_graph_inference(
        _env_str("TRI_BACK_GRAPH_INFERENCE", DEFAULT_GRAPH_INFERENCE)
    ),
    bayesian_model=_env_str("TRI_BACK_BAYESIAN_MODEL"),
    max_questions=_env_int("TRI_BACK_MAX_QUESTIONS", 20),
    bundle_red_flag_neighbourhoods=_env_bool(
        "TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS", True
    ),
    force_factor_ask=_env_str("TRI_BACK_FORCE_FACTOR_ASK"),
    session_store_dir=_env_str("TRI_BACK_SESSION_STORE_DIR", "data/sessions")
    or "data/sessions",
    checkpoint_sqlite_path=_env_str(
        "TRI_BACK_CHECKPOINT_SQLITE", "data/langgraph_checkpoints.sqlite"
    )
    or "data/langgraph_checkpoints.sqlite",
    bot_api_key=_env_str("TRI_BACK_BOT_API_KEY"),
    allow_open_api=_env_bool("TRI_BACK_ALLOW_OPEN_API", False),
    chat_rate_limit=_env_int("TRI_BACK_CHAT_RATE_LIMIT", 60),
    chat_rate_window_sec=_env_int("TRI_BACK_CHAT_RATE_WINDOW_SEC", 60),
)


def validate_retrieval_paths() -> None:
    """At least one evidence path (RAG or graph RAG) must be enabled."""
    if not settings.rag_load and not settings.graphrag_load:
        raise ValueError(
            "At least one of TRI_BACK_RAG or TRI_BACK_GRAPH_RAG must be enabled."
        )
