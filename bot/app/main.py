import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage

from typing import Any

from app.config import (
    _normalize_disposition_mode,
    bind_ablation_toggles,
    settings,
    validate_retrieval_paths,
)
from app.domains import DEFAULT_DOMAIN_ID
from app.readiness import (
    bot_provenance_payload,
    probe_graph as _default_probe_graph,
    readiness_payload,
)
from app.orchestrator.checkpointing import close_checkpointer, get_checkpointer
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.messages import transcript_from_messages, user_message_count
from app.schemas import ChatRequest, ChatResponse, RephraseRequest, RephraseResponse
from app.services.generator import effective_decoding_metadata
from app.services.generator_backends import (
    add_usage,
    begin_turn_usage,
    current_turn_schema_mode,
    current_turn_usage,
    end_turn_usage,
)
from app.session_enrichment import (
    build_disposition_record,
    build_intake_record,
    build_orchestrator_snapshot,
    current_turn_extraction,
    exposed_chat_graph,
    extract_bot_turn_interventions,
    hide_participant_graphs,
    is_disposition_turn,
)
from app.session_store import load_session, save_session
from app.orchestrator.session_resume import maybe_resume_from_session
from app.services.public_host.api_auth import (
    enforce_chat_rate_limit,
    require_bot_api_key,
)

_log = logging.getLogger(__name__)
_CHAT_FAILURE_DETAIL_MAX = 400
probe_graph = _default_probe_graph
_cached_graph_probe: tuple[bool, str] | None = None
_cached_graph_probe_fn: Any = None


def chat_outcome_fields(
    state: dict[str, Any],
    usage: dict[str, int] | None,
    *,
    turn_extraction: dict[str, Any] | None = None,
    turn_index: int | None = None,
    turn_interventions: list[str] | None = None,
    effective_schema_mode: str | None = None,
) -> dict[str, Any]:
    """Labels from the disposition brief, plus the session token total.

    Question turns keep the labels empty. ``usage`` is still returned so the
    tokens from that call stay on the running total.
    """
    primary = ""
    triage = ""
    graph_floor = ""
    agent_triage = ""
    triage_escalated = False
    agent_below_floor_clamped = False
    agent_triage_reason = ""
    if is_disposition_turn(state):
        brief = state.get("disposition_brief")
        if isinstance(brief, dict):
            primary = str(brief.get("primary_condition") or "")
            triage = str(brief.get("minimum_triage_level") or "")
            graph_floor = str(brief.get("graph_minimum_triage_level") or "")
            raw_agent = brief.get("agent_triage_level")
            agent_triage = "" if raw_agent is None else str(raw_agent)
            triage_escalated = bool(brief.get("triage_escalated_by_agent"))
            agent_below_floor_clamped = bool(brief.get("agent_below_floor_clamped"))
            agent_triage_reason = str(brief.get("agent_triage_reason") or "")
        trace = state.get("agent_trace")
        if not agent_below_floor_clamped and isinstance(trace, dict):
            agent_below_floor_clamped = bool(trace.get("agent_below_floor_clamped"))
    interventions = (
        list(turn_interventions)
        if turn_interventions is not None
        else extract_bot_turn_interventions(
            state,
            turn_extraction,
            turn_index=turn_index,
        )
    )
    question_reason = str(state.get("question_reason") or "")
    from app.domains import pack_from_state

    pack = pack_from_state(state)
    raw_mode = str(state.get("disposition_mode") or settings.disposition_mode)
    try:
        effective_mode = _normalize_disposition_mode(raw_mode)
    except ValueError:
        effective_mode = raw_mode
    graph_version = (
        ""
        if effective_mode in ("free_llm", "amie_llm")
        else (pack.graph_version or (pack.graph_csv.stem if pack.graph_csv else ""))
    )
    decoding = effective_decoding_metadata(effective_schema_mode=effective_schema_mode)
    return {
        "primary_condition": primary,
        "triage_level": triage,
        "graph_minimum_triage_level": graph_floor,
        "agent_triage_level": agent_triage,
        "triage_escalated_by_agent": triage_escalated,
        "agent_below_floor_clamped": agent_below_floor_clamped,
        "agent_triage_reason": agent_triage_reason,
        "question_reason": question_reason,
        "turn_interventions": interventions,
        "generator_backend": decoding["generator_backend"],
        "generator_model": decoding["generator_model"],
        "disposition_mode": effective_mode,
        "graph_version": graph_version,
        "effective_temperature": decoding["effective_temperature"],
        "temperature_sent": decoding["temperature_sent"],
        "thinking_config": decoding["thinking_config"],
        "effective_schema_mode": decoding["effective_schema_mode"],
        "generator_seed": decoding["generator_seed"],
        "usage": usage,
    }


def _session_usage(session_id: str) -> dict[str, Any] | None:
    try:
        existing = load_session(session_id)
    except Exception:
        _log.exception("chat usage load failed session=%s", session_id)
        return None
    if not isinstance(existing, dict):
        return None
    stored = existing.get("api_usage")
    return stored if isinstance(stored, dict) else None


def _chat_failure_detail(message: str) -> str:
    if not settings.allow_open_api:
        return "service temporarily unavailable"
    text = " ".join((message or "").split())
    if len(text) <= _CHAT_FAILURE_DETAIL_MAX:
        return text
    return text[: _CHAT_FAILURE_DETAIL_MAX - 3].rstrip() + "..."


def _chat_graph_ready() -> tuple[bool, str]:
    """Return startup-cached graph readiness, respecting test monkeypatches."""
    global _cached_graph_probe, _cached_graph_probe_fn
    if _cached_graph_probe is not None and _cached_graph_probe_fn is probe_graph:
        return _cached_graph_probe
    result = probe_graph()
    if probe_graph is _default_probe_graph:
        _cached_graph_probe = result
        _cached_graph_probe_fn = probe_graph
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cached_graph_probe, _cached_graph_probe_fn
    validate_retrieval_paths()
    # Pay GliNER / optional embedding / Vertex handshake cost at process start
    # so the first real chat turn is not a 20–40s cold start.
    from app.services.warmup import warmup_runtime

    warmup_runtime()
    _cached_graph_probe = probe_graph()
    _cached_graph_probe_fn = probe_graph
    try:
        yield
    finally:
        _cached_graph_probe = None
        _cached_graph_probe_fn = None
        close_checkpointer()

# Create FastAPI instance
# build the chat graph and get the SQLite checkpointer
app = FastAPI(
    title=settings.app_name, version=settings.app_version, lifespan=lifespan)
chat_graph = build_chat_graph(checkpointer=get_checkpointer())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name, "environment": settings.environment}


@app.get("/ready")
def ready() -> JSONResponse:
    """Readiness: RAG (if enabled), graph pack, checkpointer, generator, encoder."""
    body = readiness_payload()
    code = 200 if body["status"] == "ready" else 503
    return JSONResponse(content=body, status_code=code)


@app.get("/meta")
def meta() -> dict[str, Any]:
    """Reproducible bot provenance: prompt & KG SHA-256 digests and active toggles."""
    return bot_provenance_payload()

def _effective_chat_mode(req: ChatRequest, session_id: str) -> str:
    """Resolve effective disposition_mode for pre-graph readiness gating."""
    requested = (req.disposition_mode or "").strip().lower()
    if requested:
        try:
            return _normalize_disposition_mode(requested)
        except ValueError:
            return requested
    raw_default = str(settings.disposition_mode or "").strip().lower()
    try:
        default_mode = _normalize_disposition_mode(raw_default)
    except ValueError:
        default_mode = raw_default
    if default_mode in ("free_llm", "amie_llm"):
        return default_mode
    if not settings.graphrag_load:
        try:
            existing = load_session(session_id)
        except Exception:
            existing = None
        if isinstance(existing, dict):
            orch = existing.get("orchestrator")
            if isinstance(orch, dict):
                stored_mode = str(orch.get("disposition_mode") or "").strip().lower()
                if stored_mode:
                    try:
                        return _normalize_disposition_mode(stored_mode)
                    except ValueError:
                        return stored_mode
    return default_mode


# chat endpoint
# every time a user sends a message, this endpoint is called
@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_bot_api_key)],
)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    if not req.session_id.strip():
        raise HTTPException(status_code=400, detail="session_id is required")

    sid = req.session_id.strip()
    requested_mode = (req.disposition_mode or "").strip()
    if requested_mode:
        try:
            requested_mode = _normalize_disposition_mode(requested_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    enforce_chat_rate_limit(request, sid)
    effective_mode = _effective_chat_mode(req, sid)
    if not (effective_mode in ("free_llm", "amie_llm") and not settings.graphrag_load):
        graph_ok, graph_detail = _chat_graph_ready()
        if not graph_ok:
            _log.error("chat refused session=%s graph not ready: %s", sid, graph_detail)
            raise HTTPException(
                status_code=503,
                detail=_chat_failure_detail(f"graph not ready: {graph_detail}"),
            )

    config = {"configurable": {"thread_id": sid}} # LangGraph thread_id maps to chat session_id
    begin_turn_usage()
    try:
        maybe_resume_from_session(chat_graph, config, sid)
        state = chat_graph.invoke( # invoke the chat graph with the session_id and the user message
                                   # all other vars restored from SQLite checkpoint using thread_id
            {
                "session_id": sid,
                "messages": [HumanMessage(content=req.message)],
                "requested_triage_profile_id": (req.triage_profile_id or "").strip(),
                "requested_disposition_mode": requested_mode,
                "requested_bundle_red_flag_neighbourhoods": req.bundle_red_flag_neighbourhoods,
            },
            config,
        )
    except HTTPException:
        end_turn_usage()
        raise
    except Exception as exc:
        end_turn_usage()
        _log.exception("chat failed session=%s", sid)
        raise HTTPException(
            status_code=503,
            detail=_chat_failure_detail(f"{type(exc).__name__}: {exc}"),
        ) from exc

    # JSON snapshot for logging / auditing (in addition to LangGraph checkpoints).
    extraction_history = list(state.get("extraction_history") or [])
    transcript = transcript_from_messages(state["messages"])
    turn_index = user_message_count(transcript) or 1
    turn_extraction = current_turn_extraction(state, turn_index=turn_index)
    graph_trace = exposed_chat_graph(state)
    hide_graphs = hide_participant_graphs(state)
    factor_audit = None if hide_graphs else state.get("factor_matching_audit")
    orchestrator = build_orchestrator_snapshot(
        state,
        turn_index=turn_index,
        turn_extraction=turn_extraction,
    )
    disposition = build_disposition_record(state, turn_index=turn_index)
    intake = build_intake_record(state, turn_index=turn_index)

    # Disposition fields are only passed when this turn produced a disposition
    # record; merge_session_fields preserves prior disposition_* on question turns.
    save_kwargs: dict = {
        "clinical_checklist": state["clinical_checklist"],
        "messages": transcript,
        "extraction_history": extraction_history,
        "orchestrator": orchestrator,
        "factor_states": dict(state.get("factor_states") or {}),
        "opened_neighborhoods": list(state.get("opened_neighborhoods") or []),
        "escalated": bool(state.get("escalated")),
        "safety_reason": state.get("safety_reason"),
        "session_phase": state.get("session_phase") or "intake",
        "triage_profile_id": state.get("triage_profile_id") or DEFAULT_DOMAIN_ID,
        "ablation_toggles": dict(
            state.get("ablation_toggles") or bind_ablation_toggles(state)
        ),
        "generator_backend": settings.generator_backend,
        "generator_model": settings.generator_model,
    }
    if isinstance(state.get("kg_board"), dict):
        save_kwargs["kg_board"] = state["kg_board"]
    if state.get("consultation_phase"):
        save_kwargs["consultation_phase"] = str(state["consultation_phase"])
    if disposition is not None:
        save_kwargs["disposition"] = disposition
    if intake is not None:
        save_kwargs["intake"] = intake
    turn_schema_mode = current_turn_schema_mode()
    decoding_meta = effective_decoding_metadata(effective_schema_mode=turn_schema_mode)
    save_kwargs["decoding_metadata"] = decoding_meta
    save_kwargs["effective_temperature"] = decoding_meta["effective_temperature"]
    save_kwargs["temperature_sent"] = decoding_meta["temperature_sent"]
    save_kwargs["thinking_config"] = decoding_meta["thinking_config"]
    save_kwargs["generator_seed"] = decoding_meta["generator_seed"]
    if decoding_meta["effective_schema_mode"]:
        save_kwargs["effective_schema_mode"] = decoding_meta["effective_schema_mode"]
    usage = add_usage(_session_usage(sid), current_turn_usage())
    end_turn_usage()
    if usage is not None:
        save_kwargs["api_usage"] = usage
    try:
        save_session(sid, **save_kwargs)
    except Exception as exc:
        _log.exception("chat session save failed session=%s", sid)
        raise HTTPException(
            status_code=503,
            detail=_chat_failure_detail(f"{type(exc).__name__}: {exc}"),
        ) from exc

    coverage = state.get("coverage") or {}
    return ChatResponse(
        session_id=state["session_id"],
        response=state["final_response"],
        citations=state.get("evidence") or [],
        escalated=state["escalated"],
        safety_reason=state["safety_reason"],
        question_mode=bool(state.get("question_mode")),
        questions_asked=int(state.get("questions_asked", 0)),
        coverage_ready=bool(coverage.get("ready_for_disposition")),
        disposition_turn=is_disposition_turn(state),
        closing_prompt=bool(state.get("closing_prompt")),
        graph_traversal=graph_trace,
        reasoning_steps=[] if hide_graphs else list(state.get("reasoning_steps") or []),
        matched_factors=[] if hide_graphs else list(state.get("matched_factors") or []),
        candidate_conditions=[] if hide_graphs else list(state.get("candidate_conditions") or []),
        traversed_chunk_ids=[] if hide_graphs else list(state.get("traversed_chunk_ids") or []),
        factor_matching_audit=factor_audit,
        clinical_checklist=list(state.get("clinical_checklist") or []),
        extraction_history=extraction_history,
        turn_extraction=turn_extraction,
        **chat_outcome_fields(
            state,
            usage,
            turn_extraction=turn_extraction,
            turn_index=turn_index,
            turn_interventions=orchestrator["turn_interventions"],
            effective_schema_mode=turn_schema_mode,
        ),
    )


@app.post(
    "/api/v1/rephrase",
    response_model=RephraseResponse,
    dependencies=[Depends(require_bot_api_key)],
)
def rephrase(req: RephraseRequest, request: Request) -> RephraseResponse:
    if not req.session_id.strip() or not req.message_id.strip():
        raise HTTPException(status_code=400, detail="session_id and message_id are required")

    sid = req.session_id.strip()
    enforce_chat_rate_limit(request, sid)
    from app.services.rephrase import rephrase_session_message

    outcome = rephrase_session_message(
        session_id=sid,
        message_id=req.message_id.strip(),
        graph=chat_graph,
    )
    if outcome.status == "not_found":
        raise HTTPException(status_code=404, detail="message not found")
    if outcome.status == "already":
        raise HTTPException(status_code=409, detail="message already rephrased")
    if outcome.status == "not_question":
        raise HTTPException(status_code=400, detail="only intake questions can be rephrased")
    if outcome.status == "rejected":
        return RephraseResponse(
            session_id=sid,
            message_id=req.message_id.strip(),
            response=outcome.response,
            questions_asked=outcome.questions_asked,
            question_mode=outcome.question_mode,
            rephrased=False,
        )
    if outcome.status != "ok":
        raise HTTPException(status_code=503, detail="rephrase unavailable")
    return RephraseResponse(
        session_id=sid,
        message_id=req.message_id.strip(),
        response=outcome.response,
        questions_asked=outcome.questions_asked,
        question_mode=outcome.question_mode,
        rephrased=True,
    )
