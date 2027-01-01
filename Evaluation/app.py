"""TRI-BACK session lab and patient-dialogue evaluation.

Run from Evaluation/:
  uvicorn app:app --reload --port 8765
Then open http://127.0.0.1:8765 (the bot runs at http://127.0.0.1:8001).
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from eval_env import load_env

load_env()

from bot_auth import bot_api_key, chat_headers  # noqa: E402
from eval_config import DialogueConfig, config_from_mapping, prompt_hash
from eval_metrics import (
    INTERVENTION_SPEC,
    annotate_case_outcome,
    default_ontology_index,
    display_condition,
    display_disposition,
    extract_decoding_provenance,
    format_stop_reason,
    infer_agent_below_floor_clamped,
    suite_summary,
    summarize_case_efficiency,
    summarize_case_hallucination,
    summarize_case_ignored_evidence,
    summarize_case_interventions,
)
from eval_render import (
    ARM_LABELS,
    ARM_NAMES,
    session_graph_json,
    standalone_html,
    standalone_text,
    view_turns,
)
from eval_runner import (
    _safe,
    execute_run,
    load_card_paths,
    patient_agent_available,
    preflight,
    reconcile_run_status,
    run_in_background,
    run_is_busy,
)
from gold_labels import (
    StaleGoldError,
    any_validated_cards,
    assert_validated_gold_current,
    live_csv_sha256,
)
from session_index import (
    _decide_thought_from_trace,
    build_chat_turns,
    compact_turn_for_popup,
    derive_session_duration_sec,
    extract_session_metadata,
    format_timestamp,
    is_non_kg_mode,
    list_session_summaries,
    load_session_by_key,
    mode_key,
    mode_label,
    parse_timestamp,
    pretty_json,
    session_file_key,
    session_telemetry_payload,
    sessions_dir,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUTPUTS = HERE / "outputs"
RUNS = OUTPUTS / "runs"
STUDY_ASSETS = REPO / "prototypes" / "tri_back_study_app" / "assets"
DEFAULT_PROMPT = HERE / "patient_agent" / "references" / "patient_prompt_draft.txt"

def asset_url(path: str) -> str:
    """Append an mtime cache-buster to local /static and /study-assets URLs."""
    roots = (
        ("/static/", HERE / "static"),
        ("/study-assets/", STUDY_ASSETS),
    )
    for prefix, base in roots:
        if path.startswith(prefix):
            rel = path[len(prefix) :].split("?", 1)[0].lstrip("/")
            if not rel:
                return path
            try:
                base_resolved = base.resolve()
                target = (base_resolved / rel).resolve()
                target.relative_to(base_resolved)
                if target.is_file():
                    return f"{prefix}{rel}?v={target.stat().st_mtime_ns}"
            except (OSError, ValueError):
                return path
            return path
    return path


templates = Jinja2Templates(directory=str(HERE / "templates"))
templates.env.filters["timestamp"] = format_timestamp
templates.env.filters["cond_label"] = display_condition
templates.env.filters["disp_label"] = display_disposition
templates.env.filters["stop_label"] = format_stop_reason
templates.env.filters["mode_label"] = mode_label
templates.env.filters["mode_key"] = mode_key
templates.env.globals["asset_url"] = asset_url

app = FastAPI(title="TRI-BACK Session Lab", docs_url="/api/docs")


@app.middleware("http")
async def _no_stale_asset_cache(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    req_path = request.url.path
    if req_path.startswith(("/static/", "/study-assets/")):
        response.headers.setdefault("Cache-Control", "no-cache")
    elif "text/html" in (response.headers.get("content-type") or ""):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
if STUDY_ASSETS.is_dir():
    app.mount("/study-assets", StaticFiles(directory=str(STUDY_ASSETS)), name="study-assets")


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _load_run_manifest(run_dir: Path) -> dict[str, Any]:
    loaded = _read_json(run_dir / "run_manifest.json", {})
    return loaded if isinstance(loaded, dict) else {}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _run_when(path: Path, status: dict[str, Any]) -> tuple[str, float]:
    """Display time and a sort key. Prefer the start, then creation, then the file."""
    for key in ("started_at", "created_at", "finished_at"):
        parsed = parse_timestamp(status.get(key))
        if parsed is not None:
            return format_timestamp(parsed), parsed.timestamp()
    moment = path.stat().st_mtime if path.exists() else 0.0
    return format_timestamp(moment), moment


def _default_prompt() -> str:
    if DEFAULT_PROMPT.is_file():
        return DEFAULT_PROMPT.read_text(encoding="utf-8")
    return (
        "You are a person texting a health chatbot about your back. "
        "Answer only from the Patient_Actor card. Do not invent symptoms.\n\n"
        "PATIENT_ACTOR\n{json.dumps(Patient_Actor)}\n"
    )


def _safe_child_dir(base: Path, raw: str) -> Path:
    """Resolve a direct child directory under ``base``, rejecting traversal or separators."""
    text = str(raw or "")
    if (
        not text
        or not text.strip()
        or text in {".", ".."}
        or "/" in text
        or "\\" in text
        or "\x00" in text
        or Path(text).name != text
    ):
        raise ValueError(f"Invalid path segment: {raw!r}")
    base_resolved = base.resolve()
    resolved = (base_resolved / text).resolve()
    if resolved.parent != base_resolved:
        raise ValueError(f"Invalid path segment: {raw!r}")
    return resolved


def _safe_case_dir(run_dir: Path, raw_case_id: str) -> Path:
    """Resolve a case directory using ``_safe(case_id)`` after rejecting blank/traversal raw IDs."""
    raw_cid = str(raw_case_id or "")
    if (
        not raw_cid.strip()
        or raw_cid in {".", ".."}
        or "/" in raw_cid
        or "\\" in raw_cid
        or "\x00" in raw_cid
    ):
        raise ValueError(f"Invalid case id: {raw_case_id!r}")
    return _safe_child_dir(run_dir, _safe(raw_cid))


def _safe_filename_token(raw: str) -> str:
    """Sanitize a dynamic token for Content-Disposition filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._")
    return cleaned or "run"


def _load_run(run_id: str) -> tuple[Path, DialogueConfig, str]:
    try:
        run_dir = _safe_child_dir(RUNS, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid run id.") from exc
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_dir.name}")
    cfg = config_from_mapping(_read_json(run_dir / "config.json", {}))
    prompt_path = run_dir / "prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else _default_prompt()
    return run_dir, cfg, prompt


def _save_inputs(
    run_dir: Path,
    cfg: DialogueConfig,
    prompt: str,
    *,
    preserve_provenance: bool = False,
) -> None:
    _write_json(run_dir / "config.json", cfg.to_dict())
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    manifest = _load_run_manifest(run_dir)
    if not preserve_provenance:
        for stale_key in (
            "bot_provenance",
            "bot_provenance_captured_at",
            "ablation_toggles",
        ):
            manifest.pop(stale_key, None)
    manifest.update(
        {
            "config_hash": cfg.config_hash(),
            "prompt_hash": prompt_hash(prompt),
            "disposition_mode": cfg.disposition_mode,
            "backend": cfg.backend,
            "model": cfg.model,
            "bot_url": cfg.bot_url,
        }
    )
    _write_json(run_dir / "run_manifest.json", manifest)


def _global_settings() -> tuple[DialogueConfig, str]:
    saved = OUTPUTS / "last_config.json"
    cfg = config_from_mapping(_read_json(saved, {})) if saved.is_file() else DialogueConfig()
    return cfg, _default_prompt()


def _knob_context() -> dict[str, Any]:
    cfg, prompt = _global_settings()
    return {"cfg": cfg.to_dict(), "prompt": prompt}


def _safe_next(value: str) -> str:
    text = (value or "/").strip()
    if not text.startswith("/") or text.startswith("//") or "\\" in text:
        return "/"
    return text


def _form_config(
    form: dict[str, Any],
    *,
    allow_stub: bool | None,
    base: DialogueConfig | None = None,
) -> DialogueConfig:
    """Form values over ``base``. Settings with no control on the page keep the base value."""
    data = dict(form)
    data.pop("allow_stub", None)
    cfg = config_from_mapping(data, base)
    if allow_stub is not None:
        cfg.allow_stub = allow_stub
    return cfg


def _resolve_card_path(text: str) -> Path:
    """A card path. Backslashes count as separators, so a Windows-style line works on a Mac."""
    path = Path(text.strip().replace("\\", "/"))
    return path if path.is_absolute() else HERE / path


def _card_list(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    listed = _read_json(run_dir / "card_paths.json", [])
    paths = [Path(item) for item in listed]
    return load_card_paths(paths)


def _validated_csv_path() -> Path:
    return HERE / "osce_cards_validated_cases.csv"


def _validated_cards_dir() -> Path:
    return HERE / "cards"


def _require_fresh_validated_gold(loaded: list[tuple[Path, dict[str, Any]]]) -> str | None:
    """Fail closed when a run would score validated cards that lag the CSV."""
    cards = [card for _path, card in loaded]
    if not any_validated_cards(cards):
        return None
    try:
        return assert_validated_gold_current(
            csv_path=_validated_csv_path(),
            cards_dir=_validated_cards_dir(),
            loaded_cards=cards,
        )
    except StaleGoldError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _snapshot_run_cards(
    run_dir: Path, loaded: list[tuple[Path, dict[str, Any]]]
) -> list[tuple[Path, dict[str, Any]]]:
    """Copy the cards this run will score into ``run_dir/cards``."""
    dest_dir = run_dir / "cards"
    dest_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    snapped: list[tuple[Path, dict[str, Any]]] = []
    for src, card in loaded:
        name = Path(src.name).name
        if not name.lower().endswith(".json"):
            name = f"{card.get('case_id') or src.stem}.json"
        if name in used:
            name = f"{card.get('case_id') or src.stem}.json"
        used.add(name)
        dest = dest_dir / name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        snapped.append((dest, card))
    return snapped


def _record_gold_provenance(
    run_dir: Path, *, csv_sha256: str | None, card_count: int
) -> None:
    manifest = _load_run_manifest(run_dir)
    manifest["gold_csv_sha256"] = csv_sha256 or ""
    manifest["gold_card_count"] = card_count
    manifest["gold_snapshot_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_dir / "run_manifest.json", manifest)


def _start(run_dir: Path, cfg: DialogueConfig, prompt: str) -> None:
    cards = _card_list(run_dir)
    preflight([card for _path, card in cards], cfg)
    if not run_in_background(execute_run, run_dir, cards, cfg, prompt):
        raise HTTPException(status_code=409, detail="A run is already in progress.")


def _escalation_safety_reason(case_dir: Path) -> str:
    raw_turns = _read_json(case_dir / "raw_turns.json", {})
    messages = raw_turns.get("messages") if isinstance(raw_turns, dict) else None
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "chatbot":
            continue
        if msg.get("kind") == "escalation":
            raw = msg.get("raw") if isinstance(msg.get("raw"), dict) else {}
            reason = str(raw.get("safety_reason") or "").strip()
            if reason:
                return reason
    return ""


_RAIL_INTERVENTION_KEYS: frozenset[str] = frozenset(
    key for key, _label, _group, is_rail in INTERVENTION_SPEC if is_rail
)


def _case_rail_pills(
    interventions: dict[str, Any] | None,
    suite_row: dict[str, Any] | None,
) -> list[str]:
    active = list((interventions or {}).get("active_keys") or [])
    pills: list[str] = []
    if "triage_floor_clamped" in active or bool(
        (suite_row or {}).get("agent_below_floor_clamped")
    ):
        pills.append("Clamped")
    if "policy_override" in active or bool((suite_row or {}).get("escalated")):
        pills.append("Policy override")
    if "system_failure" in active:
        pills.append("System failure")
    other_rails = [
        key
        for key in active
        if key in _RAIL_INTERVENTION_KEYS
        and key not in {"triage_floor_clamped", "policy_override", "system_failure"}
    ]
    if other_rails:
        pills.append("Safety rail")
    return pills


def _raw_turn_messages(case_dir: Path) -> list[dict[str, Any]]:
    raw_turns = _read_json(case_dir / "raw_turns.json", {})
    messages = raw_turns.get("messages") if isinstance(raw_turns, dict) else None
    return messages if isinstance(messages, list) else []


def _hydrate_suite_row(
    case_dir: Path,
    metrics: dict[str, Any],
    suite_row: dict[str, Any],
    *,
    session: dict[str, Any] | None = None,
    ontology_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure escalated, safety_reason, clamping, interventions, and study outcomes flow cleanly on legacy and new runs."""
    row = dict(suite_row)
    if "escalated" not in row:
        legacy_escalated = bool(
            isinstance(metrics, dict)
            and metrics.get("escalated")
            and metrics.get("fail_reason") is None
            and not row.get("reached_disposition")
            and not row.get("predicted_disposition")
        )
        row["escalated"] = legacy_escalated
        if legacy_escalated:
            row["reached_disposition"] = True
            row["predicted_disposition"] = "emergency_care"
            if not row.get("stop_reason"):
                row["stop_reason"] = "policy override"
    else:
        row["escalated"] = bool(row.get("escalated"))

    if "safety_reason" not in row or (row["escalated"] and not row.get("safety_reason")):
        row["safety_reason"] = str(
            row.get("safety_reason")
            or (_escalation_safety_reason(case_dir) if row["escalated"] else "")
        )
    else:
        row["safety_reason"] = str(row.get("safety_reason") or "")

    row["agent_below_floor_clamped"] = infer_agent_below_floor_clamped(row)

    messages = _raw_turn_messages(case_dir)
    reconstructed = summarize_case_interventions(messages, session=session)
    existing_iv = row.get("interventions")
    if (
        reconstructed["total_bot_turns"] == 0
        and isinstance(existing_iv, dict)
        and isinstance(existing_iv.get("counts_by_key"), dict)
    ):
        counts = {
            k: int(v)
            for k, v in (existing_iv.get("counts_by_key") or {}).items()
            if int(v or 0) > 0
        }
        total_turns = int(existing_iv.get("total_bot_turns") or 0)
    else:
        counts = dict(reconstructed["counts_by_key"])
        total_turns = int(reconstructed["total_bot_turns"])

    if row["agent_below_floor_clamped"] and "triage_floor_clamped" not in counts:
        counts["triage_floor_clamped"] = 1
    if row["escalated"] and "policy_override" not in counts:
        counts["policy_override"] = 1

    ordered_counts = {
        key: counts[key] for key, _lbl, _grp, _rail in INTERVENTION_SPEC if counts.get(key, 0) > 0
    }
    active_keys = list(ordered_counts.keys())
    row["interventions"] = {
        "total_bot_turns": total_turns,
        "counts_by_key": ordered_counts,
        "has_rail_or_clamp": any(k in _RAIL_INTERVENTION_KEYS for k in active_keys),
        "active_keys": active_keys,
    }

    # Backfill decoding provenance from raw_turns / bot_session when absent on stored row.
    prov = extract_decoding_provenance(messages, session=session)
    for str_key in (
        "generator_backend",
        "generator_model",
        "disposition_mode",
        "graph_version",
        "thinking_config",
        "effective_schema_mode",
    ):
        if not str(row.get(str_key) or "").strip() and prov.get(str_key):
            row[str_key] = prov[str_key]
        elif str_key not in row:
            row[str_key] = prov.get(str_key, "")
    for opt_key in ("effective_temperature", "temperature_sent", "generator_seed"):
        if row.get(opt_key) is None and prov.get(opt_key) is not None:
            row[opt_key] = prov[opt_key]
        elif opt_key not in row:
            row[opt_key] = prov.get(opt_key)

    # Hydrate tokenizer-invariant efficiency counters.
    fresh_eff = summarize_case_efficiency(messages, session=session)
    existing_eff = row.get("efficiency") if isinstance(row.get("efficiency"), dict) else {}
    merged_eff: dict[str, Any] = {}
    for k in ("bot_llm_calls", "bot_prompt_chars", "bot_output_chars", "bot_reasoning_tokens"):
        merged_eff[k] = fresh_eff[k] if fresh_eff.get(k) is not None else existing_eff.get(k)
    has_live_text = bool(messages) or (
        isinstance(session, dict) and bool(session.get("messages"))
    )
    if has_live_text:
        merged_eff["bot_visible_words"] = fresh_eff["bot_visible_words"]
    elif "bot_visible_words" in existing_eff:
        merged_eff["bot_visible_words"] = existing_eff["bot_visible_words"]
    else:
        merged_eff["bot_visible_words"] = None
    row["efficiency"] = merged_eff

    # Hydrate Outcome 5 (hallucination) and Outcome 6 (ignored evidence).
    mode_for_outcomes = str(row.get("disposition_mode") or "")
    if messages or session is not None or not isinstance(row.get("hallucination"), dict):
        row["hallucination"] = summarize_case_hallucination(
            messages,
            session=session,
            disposition_mode=mode_for_outcomes,
        )
    if session is not None or not isinstance(row.get("ignored_evidence"), dict):
        row["ignored_evidence"] = summarize_case_ignored_evidence(
            str(row.get("gold_condition") or ""),
            session=session,
            disposition_mode=mode_for_outcomes,
            ontology_index=ontology_index,
        )
    return row


def _collect_run_cases(run_dir: Path, cfg: DialogueConfig) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    cases = _read_json(run_dir / "cases.json", [])
    per_case: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    ontology_index = default_ontology_index()
    if isinstance(cases, list):
        for row in cases:
            if not isinstance(row, dict):
                continue
            raw_cid = str(row.get("case_id") or "")
            try:
                case_dir = _safe_case_dir(run_dir, raw_cid)
            except ValueError:
                continue
            metrics = _read_json(case_dir / "metrics.json", {})
            qc = _read_json(case_dir / "qc.json", {})
            selected = _read_json(case_dir / "selected.json", {})
            selected_map = selected if isinstance(selected, dict) else {"session_id": row.get("session_id"), "attempt": row.get("attempt")}
            if not selected_map.get("session_id") and row.get("session_id"):
                selected_map = {**selected_map, "session_id": row.get("session_id")}
            if not selected_map.get("attempt") and row.get("attempt"):
                selected_map = {**selected_map, "attempt": row.get("attempt")}
            case_session = _load_case_session(case_dir, selected_map)
            raw_suite = metrics.get("suite") if isinstance(metrics, dict) else None
            suite_row = (
                _hydrate_suite_row(
                    case_dir,
                    metrics,
                    raw_suite,
                    session=case_session,
                    ontology_index=ontology_index,
                )
                if isinstance(raw_suite, dict)
                else None
            )
            if isinstance(suite_row, dict):
                records.append(suite_row)
                interventions = suite_row.get("interventions") or {}
            else:
                interventions = summarize_case_interventions(
                    _raw_turn_messages(case_dir),
                    session=case_session,
                )
            outcome = annotate_case_outcome(suite_row)
            gate_flags: list[str] = []
            if isinstance(metrics, dict):
                for entry in metrics.get("gate_flags") or []:
                    if isinstance(entry, dict):
                        gate_flags.extend(str(f) for f in (entry.get("flags") or []) if f)
            sid = str(row.get("session_id") or "")
            resolved_key = session_file_key(sid) if sid else None
            rail_pills = _case_rail_pills(interventions, suite_row)
            per_case.append(
                {
                    **row,
                    "metrics": metrics,
                    "qc": qc,
                    "suite_row": suite_row,
                    "outcome": outcome,
                    "interventions": interventions,
                    "has_rail_or_clamp": bool(interventions.get("has_rail_or_clamp")),
                    "rail_pills": rail_pills,
                    "sim_flags": sorted(set(gate_flags)),
                    "session_file_key": resolved_key or "",
                }
            )
    suite = suite_summary(records) if records else None
    return per_case, suite


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    sessions = list_session_summaries()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "sessions": sessions,
            "sessions_dir": str(sessions_dir()),
            "session_count": len(sessions),
            **_knob_context(),
        },
    )


@app.get("/session/{file_key}", response_class=HTMLResponse)
def session_detail(request: Request, file_key: str) -> HTMLResponse:
    data = load_session_by_key(file_key)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {file_key}")
    raw_turns = build_chat_turns(data)
    turns = [{**t, "popup": compact_turn_for_popup(t)} for t in raw_turns]
    chart = session_telemetry_payload(data)
    meta = extract_session_metadata(data)
    duration_sec = derive_session_duration_sec(data)

    factor_states = data.get("factor_states") if isinstance(data.get("factor_states"), dict) else {}
    factor_groups = {
        "affirmed": sorted(k for k, v in factor_states.items() if v == "affirmed"),
        "denied": sorted(k for k, v in factor_states.items() if v == "denied"),
        "unknown": sorted(k for k, v in factor_states.items() if v not in {"affirmed", "denied"}),
    }

    disp_history = data.get("disposition_history") or []
    latest_disp = disp_history[-1] if disp_history and isinstance(disp_history[-1], dict) else None
    latest_brief = (
        latest_disp.get("disposition_brief")
        if latest_disp and isinstance(latest_disp.get("disposition_brief"), dict)
        else {}
    )
    kg_board = data.get("kg_board") if isinstance(data.get("kg_board"), dict) else None
    bayesian_context = (
        kg_board.get("bayesian_context")
        if kg_board and isinstance(kg_board.get("bayesian_context"), dict)
        else None
    )
    ranked_conditions = latest_brief.get("ranked_conditions") or []
    if not ranked_conditions and kg_board:
        working_ddx = kg_board.get("working_ddx") or []
        if isinstance(working_ddx, list):
            ranked_conditions = working_ddx

    graph_json = session_graph_json(data.get("graph_traversal"), session=data)
    resolved_key = str(data.get("_file_key") or file_key)
    disposition_mode = meta["disposition_mode_key"]
    is_non_kg = is_non_kg_mode(disposition_mode)

    raw_reasoning_steps = (
        (latest_disp.get("reasoning_steps") if isinstance(latest_disp, dict) else None)
        or data.get("reasoning_steps")
        or []
    )
    latest_reasoning_steps = [
        {
            "title": str(step.get("title") or "").strip(),
            "summary": str(step.get("summary") or "").strip(),
        }
        for step in raw_reasoning_steps
        if isinstance(step, dict)
        and (str(step.get("title") or "").strip() or str(step.get("summary") or "").strip())
    ]

    orch_obj = data.get("orchestrator") if isinstance(data.get("orchestrator"), dict) else {}
    latest_rationale = str(
        latest_brief.get("agent_triage_reason")
        or (latest_disp.get("decide_thought") if isinstance(latest_disp, dict) else "")
        or _decide_thought_from_trace(
            latest_disp.get("agent_trace") if isinstance(latest_disp, dict) else None
        )
        or _decide_thought_from_trace(data.get("agent_trace"))
        or orch_obj.get("decide_thought")
        or ""
    ).strip()

    if (
        disposition_mode == "free_llm"
        and len(latest_reasoning_steps) == 1
        and latest_rationale
        and latest_reasoning_steps[0].get("summary") == latest_rationale
    ):
        latest_reasoning_steps = []

    has_agent_trace = bool(
        data.get("agent_trace")
        or orch_obj.get("agent_trace")
        or any(
            isinstance(h, dict) and h.get("agent_trace")
            for h in (data.get("orchestrator_history") or [])
        )
    )

    return templates.TemplateResponse(
        request,
        "session.html",
        {
            "data": data,
            "meta": meta,
            "disposition_mode": disposition_mode,
            "is_non_kg": is_non_kg,
            "latest_reasoning_steps": latest_reasoning_steps,
            "latest_rationale": latest_rationale,
            "api_calls": meta["api_calls"],
            "reasoning_tokens": meta["reasoning_tokens"],
            "duration_sec": duration_sec,
            "turns": turns,
            "chart": chart,
            "chart_json": pretty_json(chart),
            "checklist": data.get("clinical_checklist") or [],
            "orchestrator": data.get("orchestrator"),
            "latest_disposition": latest_disp,
            "latest_brief": latest_brief,
            "disposition_count": len(disp_history),
            "extraction_count": len(data.get("extraction_history") or []),
            "orchestrator_count": len(data.get("orchestrator_history") or []),
            "intake_count": len(data.get("intake_history") or []),
            "factor_states_count": len(factor_states),
            "factor_groups": factor_groups,
            "ranked_conditions": ranked_conditions,
            "kg_board": kg_board,
            "bayesian_context": bayesian_context,
            "factor_audit": data.get("factor_matching_audit"),
            "has_agent_trace": has_agent_trace,
            "has_graph_traversal": bool(data.get("graph_traversal")),
            "graph_json": graph_json,
            "consultation_phase": meta["consultation_phase"],
            "matched_factors": data.get("matched_factors") or [],
            "candidate_conditions": data.get("candidate_conditions") or [],
            "traversed_chunk_ids": data.get("traversed_chunk_ids") or [],
            "file_key": resolved_key,
            **_knob_context(),
        },
    )


@app.get("/api/sessions")
def api_sessions() -> list[dict]:
    return list_session_summaries()


@app.get("/api/session/{file_key}")
def api_session(file_key: str) -> dict:
    data = load_session_by_key(file_key)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {file_key}")
    return data


@app.get("/chat", response_class=HTMLResponse)
def chat_page(request: Request, session_id: str = "") -> HTMLResponse:
    turns: list[dict[str, Any]] = []
    sid = session_id.strip()
    activity = ""
    resolved_key = ""
    session_mode = ""
    if sid:
        data = load_session_by_key(sid)
        if data:
            raw_turns = build_chat_turns(data)
            turns = [{**t, "popup": compact_turn_for_popup(t)} for t in raw_turns]
            activity = str(data.get("_activity_display") or "")
            resolved_key = str(data.get("_file_key") or sid)
            session_mode = extract_session_metadata(data).get("disposition_mode_key") or ""
    cfg, _prompt = _global_settings()
    disposition_mode = mode_key(session_mode or cfg.disposition_mode)
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "session_id": sid,
            "session_file_key": resolved_key,
            "turns": turns,
            "activity": activity,
            "bot_url": cfg.bot_url,
            "disposition_mode": disposition_mode,
            "error": "",
            **_knob_context(),
        },
    )


@app.post("/chat")
def chat_send(
    message: str = Form(""),
    session_id: str = Form(""),
) -> RedirectResponse:
    import httpx

    text = message.strip()
    sid = session_id.strip() or f"lab_{uuid.uuid4().hex[:12]}"
    encoded_sid = quote(sid, safe="")
    if not text:
        return RedirectResponse(url=f"/chat?session_id={encoded_sid}", status_code=303)
    cfg = DialogueConfig()
    saved = OUTPUTS / "last_config.json"
    if saved.is_file():
        cfg = config_from_mapping(_read_json(saved, {}))
    payload = {
        "session_id": sid,
        "message": text,
        "triage_profile_id": cfg.triage_profile_id,
        "disposition_mode": cfg.disposition_mode,
    }
    try:
        resp = httpx.post(
            f"{cfg.bot_url.rstrip('/')}/api/v1/chat",
            json=payload,
            headers=chat_headers(cfg.bot_url),
            timeout=120.0,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            hint = (
                "The bot rejected the API key."
                if bot_api_key()
                else "Set TRI_BACK_BOT_API_KEY to the same value the bot is using."
            )
            raise HTTPException(
                status_code=502,
                detail=f"Bot chat unauthorized at {cfg.bot_url}. {hint}",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"Bot chat failed at {cfg.bot_url}: HTTP {exc.response.status_code}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Bot chat failed at {cfg.bot_url}: {exc}",
        ) from exc
    return RedirectResponse(url=f"/chat?session_id={encoded_sid}", status_code=303)


@app.get("/runs", response_class=HTMLResponse)
def runs_page(request: Request) -> HTMLResponse:
    rows = []
    if RUNS.is_dir():
        for path in sorted(RUNS.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            status = reconcile_run_status(path)
            if not isinstance(status, dict):
                status = {}
            cases = _read_json(path / "cases.json", [])
            run_cfg = config_from_mapping(_read_json(path / "config.json", {}))
            manifest = _load_run_manifest(path)
            when, sort_ts = _run_when(path, status)

            suite_records: list[dict[str, Any]] = []
            if isinstance(cases, list):
                for row in cases:
                    if not isinstance(row, dict):
                        continue
                    raw_cid = str(row.get("case_id") or "")
                    try:
                        case_dir = _safe_case_dir(path, raw_cid)
                    except ValueError:
                        continue
                    m = _read_json(case_dir / "metrics.json", {})
                    if isinstance(m, dict) and isinstance(m.get("suite"), dict):
                        suite_records.append(_hydrate_suite_row(case_dir, m, m["suite"]))
            summary = suite_summary(suite_records) if suite_records else None
            meta = (summary or {}).get("run_metadata") or {}
            run_mode = mode_key(
                meta.get("disposition_mode")
                or manifest.get("disposition_mode")
                or run_cfg.disposition_mode
            )

            rows.append(
                {
                    "run_id": path.name,
                    "state": status.get("state") or "idle",
                    "cases": len(cases) if isinstance(cases, list) else 0,
                    "message": status.get("message") or "",
                    "when": when,
                    "sort_ts": sort_ts,
                    "model": meta.get("generator_model") or "",
                    "disposition_mode": run_mode,
                    "cond_acc": (summary or {}).get("condition", {}).get("accuracy"),
                    "disp_acc": (summary or {}).get("disposition", {}).get("accuracy"),
                    "n_scored": (summary or {}).get("n_scored", 0),
                }
            )
    rows.sort(key=lambda row: row["sort_ts"], reverse=True)
    return templates.TemplateResponse(
        request,
        "runs.html",
        {
            "runs": rows,
            "patient_ready": patient_agent_available(),
            "validated_ready": (HERE / "osce_cards_validated_cases.csv").is_file(),
            "busy": run_is_busy(),
            **_knob_context(),
        },
    )


@app.post("/knobs")
async def save_knobs(request: Request) -> RedirectResponse:
    form = dict(await request.form())
    prompt = str(form.get("prompt") or "")
    cfg = _form_config(form, allow_stub=None, base=_global_settings()[0])
    _write_json(OUTPUTS / "last_config.json", cfg.to_dict())
    if prompt:
        DEFAULT_PROMPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_PROMPT.write_text(prompt, encoding="utf-8")
    return RedirectResponse(url=_safe_next(str(form.get("next") or "/")), status_code=303)


@app.get("/runs/new", response_class=HTMLResponse)
def runs_new(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "run_new.html",
        {
            "patient_ready": patient_agent_available(),
            "error": "",
            "bot_url": _global_settings()[0].bot_url,
            **_knob_context(),
        },
    )


@app.post("/runs/new")
async def runs_create(request: Request) -> RedirectResponse:
    form = dict(await request.form())
    cards = str(form.get("cards") or "")
    allow_stub = str(form.get("allow_stub") or "")
    paths = [_resolve_card_path(line.strip()) for line in cards.splitlines() if line.strip()]
    if not paths:
        raise HTTPException(status_code=400, detail="Enter at least one card path or directory.")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise HTTPException(status_code=400, detail="Card path not found: " + ", ".join(missing))
    try:
        loaded = load_card_paths(paths)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read OSCE card JSON: {exc}"
        ) from exc
    stub_on = allow_stub.strip().lower() in {"1", "true", "on", "yes"}
    if "backend" in form or "prompt" in form:
        cfg = _form_config(form, allow_stub=stub_on, base=_global_settings()[0])
    else:
        cfg = DialogueConfig(allow_stub=stub_on)
    try:
        preflight([card for _path, card in loaded], cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    gold_sha = _require_fresh_validated_gold(loaded)
    run_id = uuid.uuid4().hex[:12]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    loaded = _snapshot_run_cards(run_dir, loaded)
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in loaded])
    prompt = str(form.get("prompt") or "") or _default_prompt()
    _save_inputs(run_dir, cfg, prompt)
    _record_gold_provenance(run_dir, csv_sha256=gold_sha, card_count=len(loaded))
    _write_json(OUTPUTS / "last_config.json", cfg.to_dict())
    _write_json(
        run_dir / "status.json",
        {
            "state": "idle",
            "done": 0,
            "total": len(loaded),
            "message": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    try:
        _start(run_dir, cfg, prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{run_id}/metrics", status_code=303)


@app.post("/runs/validated")
def start_validated_suite() -> RedirectResponse:
    """Build one card per validated-CSV row and start the existing background run."""
    if not patient_agent_available():
        raise HTTPException(status_code=400, detail="The patient agent is not available.")
    from lib.cards import (
        CardError,
        card_from_validated_row,
        file_sha256,
        read_validated_csv,
        write_card,
    )

    csv_path = HERE / "osce_cards_validated_cases.csv"
    if not csv_path.is_file():
        raise HTTPException(status_code=400, detail="Validated case CSV was not found.")
    run_dir: Path | None = None
    try:
        rows = read_validated_csv(csv_path)
        digest = file_sha256(csv_path)
        built: list[tuple[Path, dict[str, Any]]] = []
        run_id = uuid.uuid4().hex[:12]
        run_dir = RUNS / run_id
        card_dir = run_dir / "cards"
        card_dir.mkdir(parents=True, exist_ok=True)
        for row in rows.values():
            card, _warnings = card_from_validated_row(
                row,
                workbook_name=csv_path.name,
                workbook_sha256=digest,
            )
            path = card_dir / f"{card['case_id']}.json"
            write_card(card, path)
            built.append((path, card))
        cfg, prompt = _global_settings()
        preflight([card for _path, card in built], cfg)
    except (CardError, ValueError, OSError) as exc:
        if run_dir is not None and run_dir.is_dir() and not (run_dir / "status.json").is_file():
            shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in built])
    _save_inputs(run_dir, cfg, prompt)
    _record_gold_provenance(run_dir, csv_sha256=digest, card_count=len(built))
    _write_json(OUTPUTS / "last_config.json", cfg.to_dict())
    _write_json(
        run_dir / "status.json",
        {
            "state": "idle",
            "done": 0,
            "total": len(built),
            "message": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    try:
        _start(run_dir, cfg, prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{run_id}/metrics", status_code=303)


@app.get("/runs/{run_id}/metrics", response_class=HTMLResponse)
def metrics_page(request: Request, run_id: str) -> HTMLResponse:
    run_dir, cfg, prompt = _load_run(run_id)
    status = reconcile_run_status(run_dir)
    if not isinstance(status, dict):
        status = {"state": "idle"}
    per_case, suite = _collect_run_cases(run_dir, cfg)
    manifest = _load_run_manifest(run_dir)
    when, _sort_ts = _run_when(run_dir, status)
    run_gold_sha = str(manifest.get("gold_csv_sha256") or "")
    current_gold_sha = live_csv_sha256(_validated_csv_path()) or ""
    suite_meta = (suite.get("run_metadata") or {}) if isinstance(suite, dict) else {}
    prov_obj = manifest.get("bot_provenance") if isinstance(manifest.get("bot_provenance"), dict) else {}
    prov_toggles = (
        prov_obj.get("config_toggles")
        if isinstance(prov_obj.get("config_toggles"), dict)
        else {}
    )
    disposition_mode = mode_key(
        suite_meta.get("disposition_mode")
        or manifest.get("disposition_mode")
        or cfg.disposition_mode
        or prov_toggles.get("disposition_mode")
    )
    is_non_kg = is_non_kg_mode(disposition_mode)
    return templates.TemplateResponse(
        request,
        "metrics.html",
        {
            "run_id": run_dir.name,
            "cfg": cfg.to_dict(),
            "prompt": prompt,
            "status": status,
            "run_when": when,
            "cases": per_case,
            "suite": suite,
            "manifest": manifest,
            "disposition_mode": disposition_mode,
            "is_non_kg": is_non_kg,
            "card_files": [path.name for path, _card in _card_list(run_dir)],
            "busy": run_is_busy(),
            "patient_ready": patient_agent_available(),
            "gold_csv_sha256": run_gold_sha,
            "live_csv_sha256": current_gold_sha,
            "gold_csv_stale": bool(
                run_gold_sha and current_gold_sha and run_gold_sha != current_gold_sha
            ),
        },
    )


@app.get("/runs/{run_id}/export.json")
def export_run_json(run_id: str) -> Response:
    run_dir, cfg, _prompt = _load_run(run_id)
    status = reconcile_run_status(run_dir)
    per_case, suite = _collect_run_cases(run_dir, cfg)
    manifest = _load_run_manifest(run_dir)
    safe_id = run_dir.name
    filename_token = _safe_filename_token(safe_id)
    payload = {
        "run_id": safe_id,
        "status": status,
        "config": cfg.to_dict(),
        "manifest": manifest,
        "bot_provenance": manifest.get("bot_provenance"),
        "suite": suite,
        "cases": [
            {
                "case_id": c.get("case_id"),
                "session_id": c.get("session_id"),
                "session_file_key": c.get("session_file_key"),
                "sim_gate_pass": bool(c.get("pass")),
                "sim_flags": c.get("sim_flags") or [],
                "has_rail_or_clamp": bool(c.get("has_rail_or_clamp")),
                "interventions": c.get("interventions"),
                "outcome": c.get("outcome"),
                "suite": c.get("suite_row"),
            }
            for c in per_case
        ],
    }
    return JSONResponse(
        content=payload,
        headers={
            "Content-Disposition": f'attachment; filename="triback_run_{filename_token}.json"'
        },
    )


@app.get("/runs/{run_id}/export.csv")
def export_run_csv(run_id: str) -> Response:
    run_dir, cfg, _prompt = _load_run(run_id)
    per_case, _suite = _collect_run_cases(run_dir, cfg)
    filename_token = _safe_filename_token(run_dir.name)

    buf = io.StringIO()
    fields = [
        "case_id",
        "session_id",
        "reached_disposition",
        "gold_condition",
        "predicted_condition",
        "condition_status",
        "gold_disposition",
        "predicted_disposition",
        "disposition_status",
        "graph_disposition",
        "agent_disposition",
        "triage_escalated_by_agent",
        "agent_below_floor_clamped",
        "escalated",
        "has_rail_or_clamp",
        "interventions",
        "safety_reason",
        "stop_reason",
        "questions_asked",
        "duration_sec",
        "tokens_bot",
        "tokens_patient",
        "tokens_total",
        "hallucinated_any",
        "hallucinated_count",
        "ignored_evidence_share",
        "ignored_evidence_closed_none",
        "bot_llm_calls",
        "bot_prompt_chars",
        "bot_output_chars",
        "bot_reasoning_tokens",
        "bot_visible_words",
        "generator_backend",
        "generator_model",
        "disposition_mode",
        "graph_version",
        "effective_temperature",
        "thinking_config",
        "effective_schema_mode",
        "generator_seed",
        "sim_gate_pass",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for c in per_case:
        s = c.get("suite_row") or {}
        o = c.get("outcome") or {}
        iv = c.get("interventions") if isinstance(c.get("interventions"), dict) else {}
        tok = s.get("tokens") if isinstance(s.get("tokens"), dict) else {}
        eff = s.get("efficiency") if isinstance(s.get("efficiency"), dict) else {}
        hal = s.get("hallucination") if isinstance(s.get("hallucination"), dict) else {}
        ie = s.get("ignored_evidence") if isinstance(s.get("ignored_evidence"), dict) else {}
        ie_applicable = bool(ie.get("applicable"))
        writer.writerow(
            {
                "case_id": c.get("case_id") or "",
                "session_id": c.get("session_id") or "",
                "reached_disposition": bool(s.get("reached_disposition")),
                "gold_condition": o.get("gold_condition_label") or s.get("gold_condition") or "",
                "predicted_condition": o.get("predicted_condition_label") or s.get("predicted_condition") or "",
                "condition_status": o.get("condition_status") or "",
                "gold_disposition": o.get("gold_disposition_label") or s.get("gold_disposition") or "",
                "predicted_disposition": o.get("predicted_disposition_label") or s.get("predicted_disposition") or "",
                "disposition_status": o.get("disposition_status") or "",
                "graph_disposition": o.get("graph_disposition_label") or s.get("graph_disposition") or "",
                "agent_disposition": o.get("agent_disposition_label") or s.get("agent_disposition") or "",
                "triage_escalated_by_agent": bool(s.get("triage_escalated_by_agent")),
                "agent_below_floor_clamped": bool(s.get("agent_below_floor_clamped")),
                "escalated": bool(s.get("escalated")),
                "has_rail_or_clamp": bool(c.get("has_rail_or_clamp")),
                "interventions": ";".join(iv.get("active_keys") or []),
                "safety_reason": s.get("safety_reason") or "",
                "stop_reason": s.get("stop_reason") or "",
                "questions_asked": s.get("questions_asked") if s.get("questions_asked") is not None else "",
                "duration_sec": s.get("duration_sec") if s.get("duration_sec") is not None else "",
                "tokens_bot": tok.get("bot") if tok.get("bot") is not None else "",
                "tokens_patient": tok.get("patient") if tok.get("patient") is not None else "",
                "tokens_total": tok.get("total") if tok.get("total") is not None else "",
                "hallucinated_any": bool(hal.get("any")) if hal else "",
                "hallucinated_count": hal.get("count") if hal.get("count") is not None else "",
                "ignored_evidence_share": (
                    ie.get("unclosed_share")
                    if ie_applicable and ie.get("unclosed_share") is not None
                    else ""
                ),
                "ignored_evidence_closed_none": (
                    bool(ie.get("closed_none"))
                    if ie_applicable and ie.get("closed_none") is not None
                    else ""
                ),
                "bot_llm_calls": eff.get("bot_llm_calls") if eff.get("bot_llm_calls") is not None else "",
                "bot_prompt_chars": eff.get("bot_prompt_chars") if eff.get("bot_prompt_chars") is not None else "",
                "bot_output_chars": eff.get("bot_output_chars") if eff.get("bot_output_chars") is not None else "",
                "bot_reasoning_tokens": eff.get("bot_reasoning_tokens") if eff.get("bot_reasoning_tokens") is not None else "",
                "bot_visible_words": eff.get("bot_visible_words") if eff.get("bot_visible_words") is not None else "",
                "generator_backend": s.get("generator_backend") or "",
                "generator_model": s.get("generator_model") or "",
                "disposition_mode": s.get("disposition_mode") or "",
                "graph_version": s.get("graph_version") or "",
                "effective_temperature": s.get("effective_temperature") if s.get("effective_temperature") is not None else "",
                "thinking_config": s.get("thinking_config") or "",
                "effective_schema_mode": s.get("effective_schema_mode") or "",
                "generator_seed": s.get("generator_seed") if s.get("generator_seed") is not None else "",
                "sim_gate_pass": bool(c.get("pass")),
            }
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="triback_run_{filename_token}.csv"'
        },
    )


@app.post("/runs/{run_id}/again")
async def run_again(run_id: str, request: Request) -> RedirectResponse:
    run_dir, saved_cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    prompt = str(form.get("prompt") or "")
    action = str(form.get("action") or "")
    cfg = _form_config(form, allow_stub=None, base=saved_cfg)
    _save_inputs(run_dir, cfg, prompt, preserve_provenance=(action == "save_prompt"))
    encoded_run_id = quote(run_dir.name, safe="")
    if action == "save_prompt":
        DEFAULT_PROMPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_PROMPT.write_text(prompt, encoding="utf-8")
        return RedirectResponse(url=f"/runs/{encoded_run_id}/metrics", status_code=303)
    _write_json(OUTPUTS / "last_config.json", cfg.to_dict())
    try:
        _start(run_dir, cfg, prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{encoded_run_id}/metrics", status_code=303)


@app.get("/runs/{run_id}/status")
def run_status(run_id: str) -> dict[str, Any]:
    """Progress the metrics page polls while a dialogue is running."""
    run_dir, _cfg, _prompt = _load_run(run_id)
    status = reconcile_run_status(run_dir)
    if not isinstance(status, dict):
        status = {"state": "idle"}
    return {
        "state": status.get("state") or "idle",
        "done": status.get("done") or 0,
        "total": status.get("total") or 0,
        "message": status.get("message") or "",
        "started_at": status.get("started_at") or "",
        "finished_at": status.get("finished_at") or "",
    }


@app.post("/runs/{run_id}/cards")
async def upload_cards(run_id: str, request: Request) -> RedirectResponse:
    """Replace this run's cards with the uploaded OSCE JSON files. One dialogue each."""
    run_dir, _cfg, _prompt = _load_run(run_id)
    form = await request.form()
    uploads = [item for item in form.getlist("cards") if getattr(item, "filename", None)]
    if not uploads:
        raise HTTPException(status_code=400, detail="Choose at least one OSCE card.")
    dest_dir = run_dir / "cards"
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for item in uploads:
        name = Path(str(item.filename)).name
        if not name.lower().endswith(".json"):
            raise HTTPException(status_code=400, detail=f"{name} is not a JSON card.")
        raw = await item.read()
        try:
            card = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"{name} is not a JSON card.") from exc
        if not isinstance(card, dict) or "Patient_Actor" not in card:
            raise HTTPException(status_code=400, detail=f"{name} is not an OSCE card.")
        path = dest_dir / name
        path.write_bytes(raw)
        saved.append(path)
    loaded = load_card_paths(saved)
    try:
        preflight([card for _path, card in loaded], DialogueConfig())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    gold_sha = _require_fresh_validated_gold(loaded)
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in loaded])
    _record_gold_provenance(run_dir, csv_sha256=gold_sha, card_count=len(loaded))
    return RedirectResponse(url=f"/runs/{quote(run_dir.name, safe='')}/metrics", status_code=303)


_ARM_DOWNLOAD_MAP: dict[str, tuple[int, str, str]] = {
    f"{stem}.{ext}": (arm, stem, ext)
    for arm, stem in ARM_NAMES.items()
    for ext in ("html", "txt")
}


def _live_arm_asset(name: str) -> Path | None:
    sources = {
        "cytoscape-3.30.4.min.js": HERE / "static" / "cytoscape-3.30.4.min.js",
        "tri_back_cytoscape.js": STUDY_ASSETS / "tri_back_cytoscape.js",
        "tri_back_cytoscape.css": STUDY_ASSETS / "tri_back_cytoscape.css",
        "graph_inline.js": STUDY_ASSETS / "graph_inline.js",
    }
    candidate = sources.get(name)
    return candidate if candidate is not None and candidate.is_file() else None


def _load_case_session(case_dir: Path, selected: dict[str, Any] | None) -> dict[str, Any] | None:
    session_id = str((selected or {}).get("session_id") or "")
    session = load_session_by_key(session_id) if session_id else None
    if isinstance(session, dict):
        return session
    attempt = (selected or {}).get("attempt")
    candidates: list[Path] = []
    if isinstance(attempt, int) and attempt > 0:
        candidates.append(case_dir / f"attempt_{attempt:02d}" / "bot_session.json")
    candidates.append(case_dir / "bot_session.json")
    if not (isinstance(attempt, int) and attempt > 0):
        candidates.append(case_dir / "attempt_01" / "bot_session.json")
    for fallback in candidates:
        loaded = _read_json(fallback, None)
        if isinstance(loaded, dict):
            return loaded
    return None


@app.get("/runs/{run_id}/{case_id}/file/{name}")
def download_arm_file(run_id: str, case_id: str, name: str) -> Response:
    allowed = {
        "arm1_low.html",
        "arm2_med.html",
        "arm3_high.html",
        "arm1_low.txt",
        "arm2_med.txt",
        "arm3_high.txt",
        "cytoscape-3.30.4.min.js",
        "tri_back_cytoscape.js",
        "tri_back_cytoscape.css",
        "graph_inline.js",
    }
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown file.")
    run_dir, _cfg, _prompt = _load_run(run_id)
    try:
        case_dir = _safe_case_dir(run_dir, case_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid case id.") from exc
    path = case_dir / name

    arm_spec = _ARM_DOWNLOAD_MAP.get(name)
    raw_turns_path = case_dir / "raw_turns.json"
    if arm_spec is not None and raw_turns_path.is_file():
        arm, stem, ext = arm_spec
        payload = _read_json(raw_turns_path, {})
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if isinstance(messages, list):
            selected = _read_json(case_dir / "selected.json", {})
            session = _load_case_session(case_dir, selected if isinstance(selected, dict) else None)
            turns = view_turns(messages, arm, session=session)
            if ext == "html":
                content = standalone_html(turns, title=stem, arm=arm)
                media_type = "text/html; charset=utf-8"
            else:
                content = standalone_text(turns)
                media_type = "text/plain; charset=utf-8"
            return Response(
                content=content,
                media_type=media_type,
                headers={
                    "Content-Disposition": f'attachment; filename="{name}"',
                    "Cache-Control": "no-store",
                },
            )

    live_asset = _live_arm_asset(name)
    if live_asset is not None and case_dir.is_dir() and (path.is_file() or raw_turns_path.is_file()):
        return FileResponse(live_asset, filename=name, headers={"Cache-Control": "no-cache"})

    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not written yet.")
    return FileResponse(path, filename=name, headers={"Cache-Control": "no-cache"})


@app.get("/runs/{run_id}/{case_id}/arm/{arm}", response_class=HTMLResponse)
def arm_page(request: Request, run_id: str, case_id: str, arm: int) -> HTMLResponse:
    if arm not in ARM_LABELS:
        raise HTTPException(status_code=404, detail="Arm must be 1, 2, or 3.")
    run_dir, cfg, _prompt = _load_run(run_id)
    status = reconcile_run_status(run_dir)
    if not isinstance(status, dict):
        status = {}
    when, _sort_ts = _run_when(run_dir, status)
    try:
        case_dir = _safe_case_dir(run_dir, case_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid case id.") from exc
    payload = _read_json(case_dir / "raw_turns.json", {})
    messages = payload.get("messages") or []
    selected = _read_json(case_dir / "selected.json", {})
    selected_map = selected if isinstance(selected, dict) else {}
    session_id = str(selected_map.get("session_id") or "")
    session = _load_case_session(case_dir, selected_map)
    resolved_key = (
        str(session.get("_file_key") or "")
        if isinstance(session, dict) and session.get("_file_key")
        else (session_file_key(session_id) or "" if session_id else "")
    )
    turns = view_turns(messages, arm, session=session)
    paired = (
        [t for t in build_chat_turns(session) if t.get("assistant") is not None]
        if isinstance(session, dict)
        else []
    )
    raw_bot_msgs = [
        m
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "chatbot"
        and m.get("kind") != "intro"
    ]
    bot_turns = [
        t for t in turns if t.get("role") == "chatbot" and t.get("kind") != "intro"
    ]
    for idx, view in enumerate(bot_turns, start=1):
        pair = paired[idx - 1] if idx - 1 < len(paired) else {"turn_index": idx}
        raw_msg = raw_bot_msgs[idx - 1] if idx - 1 < len(raw_bot_msgs) else None
        if paired or raw_msg is not None:
            view["hover"] = compact_turn_for_popup(pair, raw_turn=raw_msg)
    metrics = _read_json(case_dir / "metrics.json", {})
    raw_suite = metrics.get("suite") if isinstance(metrics, dict) else None
    suite_row = (
        _hydrate_suite_row(case_dir, metrics, raw_suite, session=session)
        if isinstance(raw_suite, dict)
        else None
    )
    outcome = annotate_case_outcome(suite_row)
    manifest = _load_run_manifest(run_dir)
    disposition_mode = mode_key(
        (suite_row.get("disposition_mode") if isinstance(suite_row, dict) else "")
        or (extract_session_metadata(session).get("disposition_mode") if isinstance(session, dict) else "")
        or manifest.get("disposition_mode")
        or cfg.disposition_mode
    )
    is_non_kg = is_non_kg_mode(disposition_mode)
    return templates.TemplateResponse(
        request,
        "arm.html",
        {
            "run_id": run_dir.name,
            "run_when": when,
            "case_id": case_dir.name,
            "arm": arm,
            "arm_label": ARM_LABELS[arm],
            "turns": turns,
            "session_id": session_id,
            "session_file_key": resolved_key,
            "metrics": metrics,
            "suite_row": suite_row if isinstance(suite_row, dict) else None,
            "outcome": outcome,
            "disposition_mode": disposition_mode,
            "is_non_kg": is_non_kg,
            "selected": selected,
            "qc": _read_json(case_dir / "qc.json", {}),
        },
    )
