import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def env_lookup(name: str) -> str | None:
    """Return stripped non-empty environment value for ``name``, or ``None``."""
    raw = os.environ.get(name)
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


def _env_optional_bool(name: str) -> bool | None:
    raw = env_lookup(name)
    if raw is None:
        return None
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean for {name}: {raw!r}")


def _env_str(name: str, default: str | None = None) -> str | None:
    v = env_lookup(name)
    return v if v else default


def _env_float(name: str, default: float) -> float:
    v = env_lookup(name)
    if not v:
        return default
    return float(v)


def _env_optional_float(name: str) -> float | None:
    v = env_lookup(name)
    if not v:
        return None
    return float(v)


def _env_int(name: str, default: int) -> int:
    v = env_lookup(name)
    if not v:
        return default
    return int(v)


def _env_optional_int(name: str) -> int | None:
    v = env_lookup(name)
    if not v:
        return None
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
DEFAULT_OPENAI_AUTH = "api_key"


def _normalize_generator_backend(raw: str | None) -> str:
    value = (raw or DEFAULT_GENERATOR_BACKEND).strip().lower()
    if value not in ("local", "vertex", "openai_compat"):
        raise ValueError(
            f"unsupported TRI_BACK_GENERATOR_BACKEND: {raw!r} "
            "(supported: local, vertex, openai_compat)"
        )
    return value


def _normalize_openai_auth(raw: str | None) -> str:
    value = (raw or DEFAULT_OPENAI_AUTH).strip().lower()
    if value not in ("api_key", "adc"):
        raise ValueError(
            f"unsupported TRI_BACK_OPENAI_AUTH: {raw!r} "
            "(supported: api_key, adc)"
        )
    return value


DEFAULT_DISPOSITION_MODE = "amie_kg"
DEFAULT_GRAPH_INFERENCE = "unranked"
DEFAULT_THINKING_LEVEL = "MINIMAL"
_VALID_THINKING_LEVELS: frozenset[str] = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH"})
DEFAULT_KG_BOARD_SORT = "heuristic"
_VALID_KG_BOARD_SORTS: frozenset[str] = frozenset({"heuristic", "alphabetical"})


def _normalize_thinking_level(raw: str | None) -> str:
    """Normalize Vertex thinking level, falling back to ``DEFAULT_THINKING_LEVEL``."""
    value = (raw or DEFAULT_THINKING_LEVEL).strip().upper()
    if value not in _VALID_THINKING_LEVELS:
        return DEFAULT_THINKING_LEVEL
    return value


def _normalize_kg_board_sort(raw: str | None) -> str:
    """Normalize KG board sort mode, falling back to ``DEFAULT_KG_BOARD_SORT``."""
    value = (raw or DEFAULT_KG_BOARD_SORT).strip().lower()
    if value not in _VALID_KG_BOARD_SORTS:
        return DEFAULT_KG_BOARD_SORT
    return value


def _normalize_disposition_mode(raw: str | None) -> str:
    """Disposition reasoning mode: ``amie_kg``, ``bayesian``, ``amie_llm``, or ``free_llm``.

    Legacy alias ``llm`` normalizes to ``amie_kg`` so existing ``.env`` files
    and saved sessions migrate cleanly without inverting arm meanings.

    ``bayesian`` supplies advisory condition posteriors, moving-answer drivers,
    and optional factor-ranking hints to AMIE Step 2 and logs them on the brief
    and trace (fail-closed until a model is configured). It is independent of
    ``TRI_BACK_GRAPH_INFERENCE``.
    """
    value = (raw or DEFAULT_DISPOSITION_MODE).strip().lower()
    if value == "llm":
        return "amie_kg"
    if value not in ("amie_kg", "bayesian", "amie_llm", "free_llm"):
        raise ValueError(
            f"unsupported TRI_BACK_DISPOSITION_MODE: {raw!r} "
            "(supported: amie_kg, bayesian, amie_llm, free_llm; legacy alias: llm -> amie_kg)"
        )
    return value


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


def default_ablation_toggles() -> dict[str, Any]:
    """Return a fresh dict of the current settings-backed validation ablation toggles."""
    return {
        "triage_floor_clamp": bool(settings.triage_floor_clamp),
        "closing_prompt": bool(settings.closing_prompt),
        "kg_board_sort": _normalize_kg_board_sort(settings.kg_board_sort),
    }


def _normalize_ablation_toggles(raw: Any) -> dict[str, Any]:
    """Normalize a partial/stored ablation toggles dict, filling missing keys from settings."""
    out = default_ablation_toggles()
    if not isinstance(raw, Mapping):
        return out
    if isinstance(raw.get("triage_floor_clamp"), bool):
        out["triage_floor_clamp"] = raw["triage_floor_clamp"]
    if isinstance(raw.get("closing_prompt"), bool):
        out["closing_prompt"] = raw["closing_prompt"]
    raw_sort = raw.get("kg_board_sort")
    if isinstance(raw_sort, str) and raw_sort.strip():
        out["kg_board_sort"] = _normalize_kg_board_sort(raw_sort)
    return out


def bind_ablation_toggles(state: dict) -> dict[str, Any]:
    """Stamp ``ablation_toggles`` on the first turn; later turns keep it."""
    existing = state.get("ablation_toggles")
    if isinstance(existing, dict):
        normalized = _normalize_ablation_toggles(existing)
        state["ablation_toggles"] = normalized
        return normalized
    toggles = default_ablation_toggles()
    state["ablation_toggles"] = toggles
    return toggles


def triage_floor_clamp_enabled(state: Mapping[str, Any] | None = None) -> bool:
    """Resolve effective triage floor clamp toggle for ``state``."""
    if isinstance(state, Mapping):
        toggles = state.get("ablation_toggles")
        if isinstance(toggles, Mapping) and isinstance(
            toggles.get("triage_floor_clamp"), bool
        ):
            return toggles["triage_floor_clamp"]
    return bool(settings.triage_floor_clamp)


def closing_prompt_enabled(state: Mapping[str, Any] | None = None) -> bool:
    """Resolve effective pre-disposition closing prompt toggle for ``state``."""
    if isinstance(state, Mapping):
        toggles = state.get("ablation_toggles")
        if isinstance(toggles, Mapping) and isinstance(
            toggles.get("closing_prompt"), bool
        ):
            return toggles["closing_prompt"]
    return bool(settings.closing_prompt)


def effective_kg_board_sort(state: Mapping[str, Any] | None = None) -> str:
    """Resolve effective KG board sort mode for ``state``."""
    if isinstance(state, Mapping):
        toggles = state.get("ablation_toggles")
        if isinstance(toggles, Mapping):
            raw_sort = toggles.get("kg_board_sort")
            if isinstance(raw_sort, str) and raw_sort.strip():
                return _normalize_kg_board_sort(raw_sort)
    return _normalize_kg_board_sort(settings.kg_board_sort)


def _normalize_graph_inference(raw: str | None) -> str:
    """Graph condition inference backend (unranked default; Bayesian is a future hook)."""
    value = (raw or DEFAULT_GRAPH_INFERENCE).strip().lower()
    if value not in ("unranked", "bayesian"):
        raise ValueError(
            f"unsupported TRI_BACK_GRAPH_INFERENCE: {raw!r} "
            "(supported: unranked, bayesian)"
        )
    return value


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    app_name: str = "TRI-BACK"
    app_version: str = "0.1.5"
    environment: str = "dev"
    encoder_max_length: int = 256
    # RAG ingest + query embeddings (Clinical_sBERT via sentence-transformers by default).
    encoder_model_dir: str = DEFAULT_RAG_EMBEDDING_MODEL_DIR
    rag_embedding_backend: str = "sentence_transformers"
    rag_embedding_normalize: bool = True
    generator_model_dir: str = DEFAULT_GENERATOR_MODEL_DIR
    # ``local`` (safetensors), ``vertex`` (Gemini on Vertex AI), or ``openai_compat`` (HTTP chat completions).
    generator_backend: str = DEFAULT_GENERATOR_BACKEND
    generator_model: str = DEFAULT_VERTEX_MODEL
    thinking_level: str = DEFAULT_THINKING_LEVEL
    vertex_project_id: str | None = None
    vertex_location: str = DEFAULT_VERTEX_LOCATION
    vertex_send_temperature: bool = False
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    openai_auth: str = DEFAULT_OPENAI_AUTH
    openai_timeout_sec: float = 300.0
    openai_strict_schema: bool = True
    openai_enable_thinking: bool | None = None
    generator_temperature: float | None = None
    generator_seed: int | None = None
    chroma_persist_path: str = "data/chroma"
    # Vector length for Chroma (default 768 for common clinical SBERT).
    encoder_embedding_dim: int = 768
    rag_top_k: int = 10
    # Single toggle for all optional advisory local encoders (GliNER, SaT splitter, miniBERT query classifier).
    # Default OFF for lean LLM-to-KG runs and Cloud Run.
    local_encoders_load: bool = False
    gliner_model_dir: str = DEFAULT_GLINER_MODEL_DIR
    gliner_ner_threshold: float = 0.5
    query_classifier_dir: str = DEFAULT_QUERY_CLASSIFIER_DIR
    sat_splitter_dir: str = DEFAULT_SAT_SPLITTER_DIR
    # Path 1: Clinical_sBERT + Chroma semantic search + checklist->chunk lexical match -> generator evidence.
    rag_load: bool = True
    # Path 2: Local graph traversal (checklist->factors; optional chunk seeds when RAG enabled).
    graphrag_load: bool = True
    # Clinical reasoner: "amie_kg" (AMIE-KG reasoning over unranked KG; legacy alias: "llm"),
    # "bayesian" (advisory BN posteriors, drivers, and optional factor hints for Step 2),
    # "amie_llm" (vanilla 3-step AMIE without KG/HPI board),
    # or "free_llm" (KG-free single-call LLM baseline).
    disposition_mode: str = DEFAULT_DISPOSITION_MODE
    # Step 3 draft wording repair and length bounds.
    route_max_repair_calls: int = 1
    route_max_reply_chars: int = 1200
    # Condition scorer used by structural graph traversal only.
    # Independent of disposition_mode. ``bayesian`` here still fails closed.
    graph_inference: str = DEFAULT_GRAPH_INFERENCE
    # Reviewed Bayesian model file. Empty until a later loader patch.
    bayesian_model: str | None = None
    # Max intake questions per session before best-effort disposition.
    max_questions: int = 10
    # Bundle newly opened red-flag condition neighbourhoods into a single multi-factor turn.
    # Set TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS=0 to revert to one-by-one factor questions.
    bundle_red_flag_neighbourhoods: bool = True
    # Validation ablation toggles
    triage_floor_clamp: bool = True
    closing_prompt: bool = True
    kg_board_sort: str = DEFAULT_KG_BOARD_SORT
    session_store_dir: str = "data/sessions"
    # LangGraph SqliteSaver; thread_id maps to chat session_id.
    checkpoint_sqlite_path: str = "data/langgraph_checkpoints.sqlite"
    # Shared secret for study UI -> bot chat calls.
    bot_api_key: str | None = None
    # When True, an empty bot_api_key is allowed (local and tests only).
    allow_open_api: bool = False
    # Sliding-window limits for POST /api/v1/chat and POST /api/v1/rephrase (0 disables).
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
    thinking_level=_normalize_thinking_level(
        _env_str("TRI_BACK_THINKING_LEVEL", DEFAULT_THINKING_LEVEL)
    ),
    vertex_project_id=_env_str("TRI_BACK_VERTEX_PROJECT_ID"),
    vertex_location=_env_str("TRI_BACK_VERTEX_LOCATION", DEFAULT_VERTEX_LOCATION)
    or DEFAULT_VERTEX_LOCATION,
    vertex_send_temperature=_env_bool("TRI_BACK_VERTEX_SEND_TEMPERATURE", False),
    openai_base_url=_env_str("TRI_BACK_OPENAI_BASE_URL"),
    openai_api_key=_env_str("TRI_BACK_OPENAI_API_KEY"),
    openai_auth=_normalize_openai_auth(
        _env_str("TRI_BACK_OPENAI_AUTH", DEFAULT_OPENAI_AUTH)
    ),
    openai_timeout_sec=_env_float("TRI_BACK_OPENAI_TIMEOUT_SEC", 300.0),
    openai_strict_schema=_env_bool("TRI_BACK_OPENAI_STRICT_SCHEMA", True),
    openai_enable_thinking=_env_optional_bool("TRI_BACK_OPENAI_ENABLE_THINKING"),
    generator_temperature=_env_optional_float("TRI_BACK_GENERATOR_TEMPERATURE"),
    generator_seed=_env_optional_int("TRI_BACK_GENERATOR_SEED"),
    chroma_persist_path=_env_str("TRI_BACK_CHROMA_PATH", "data/chroma") or "data/chroma",
    encoder_embedding_dim=_env_int("TRI_BACK_ENCODER_DIM", 768),
    rag_top_k=_env_int("TRI_BACK_RAG_TOP_K", 10),
    local_encoders_load=_env_bool("TRI_BACK_LOCAL_ENCODERS", False),
    gliner_model_dir=_env_str("TRI_BACK_GLINER_MODEL_DIR", DEFAULT_GLINER_MODEL_DIR)
    or DEFAULT_GLINER_MODEL_DIR,
    gliner_ner_threshold=_env_float("TRI_BACK_GLINER_NER_THRESHOLD", 0.5),
    query_classifier_dir=_env_str(
        "TRI_BACK_QUERY_CLASSIFIER_DIR", DEFAULT_QUERY_CLASSIFIER_DIR
    )
    or DEFAULT_QUERY_CLASSIFIER_DIR,
    sat_splitter_dir=_env_str("TRI_BACK_SAT_SPLITTER_DIR", DEFAULT_SAT_SPLITTER_DIR)
    or DEFAULT_SAT_SPLITTER_DIR,
    rag_load=_env_bool("TRI_BACK_RAG", True),
    graphrag_load=_env_bool("TRI_BACK_GRAPH_RAG", True),
    disposition_mode=_normalize_disposition_mode(
        _env_str("TRI_BACK_DISPOSITION_MODE", DEFAULT_DISPOSITION_MODE)
    ),
    route_max_repair_calls=_env_int("TRI_BACK_ROUTE_MAX_REPAIR_CALLS", 1),
    route_max_reply_chars=_env_int("TRI_BACK_ROUTE_MAX_REPLY_CHARS", 1200),
    graph_inference=_normalize_graph_inference(
        _env_str("TRI_BACK_GRAPH_INFERENCE", DEFAULT_GRAPH_INFERENCE)
    ),
    bayesian_model=_env_str("TRI_BACK_BAYESIAN_MODEL"),
    max_questions=_env_int("TRI_BACK_MAX_QUESTIONS", 10),
    bundle_red_flag_neighbourhoods=_env_bool(
        "TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS", True
    ),
    # Validation ablation toggles
    triage_floor_clamp=_env_bool("TRI_BACK_TRIAGE_FLOOR_CLAMP", True),
    closing_prompt=_env_bool("TRI_BACK_CLOSING_PROMPT", True),
    kg_board_sort=_normalize_kg_board_sort(
        _env_str("TRI_BACK_KG_BOARD_SORT", DEFAULT_KG_BOARD_SORT)
    ),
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
    """At least one evidence path (RAG or graph RAG) must be enabled unless mode is KG-free."""
    if (
        not settings.rag_load
        and not settings.graphrag_load
        and _normalize_disposition_mode(settings.disposition_mode)
        not in ("free_llm", "amie_llm")
    ):
        raise ValueError(
            "At least one of TRI_BACK_RAG or TRI_BACK_GRAPH_RAG must be enabled."
        )
