"""TRI-BACK session lab and patient-dialogue evaluation.

Run from Evaluation/:
  uvicorn app:app --reload --port 8765
Then open http://127.0.0.1:8001 is the bot; this app is http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from eval_env import load_env

load_env()

from bot_auth import bot_api_key, chat_headers  # noqa: E402
from eval_config import DialogueConfig, config_from_mapping, prompt_hash
from eval_metrics import suite_summary, word_count
from eval_render import ARM_LABELS, view_turns
from eval_runner import (
    execute_run,
    freeze_bank,
    reconcile_run_status,
    load_card_paths,
    patient_agent_available,
    preflight,
    run_in_background,
    run_is_busy,
    stage_a,
    top_stage_a,
)
from session_index import (
    build_chat_turns,
    engagement_chart_payload,
    format_timestamp,
    list_session_summaries,
    load_session_by_key,
    parse_timestamp,
    pretty_json,
    sessions_dir,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUTPUTS = HERE / "outputs"
RUNS = OUTPUTS / "runs"
BANKS = OUTPUTS / "bank"
EVALS = OUTPUTS / "eval"
STUDY_ASSETS = REPO / "prototypes" / "tri_back_study_app" / "assets"
DEFAULT_PROMPT = HERE / "patient_agent" / "references" / "patient_prompt_draft.txt"

templates = Jinja2Templates(directory=str(HERE / "templates"))
templates.env.filters["timestamp"] = format_timestamp

app = FastAPI(title="TRI-BACK Session Lab", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
if STUDY_ASSETS.is_dir():
    app.mount("/study-assets", StaticFiles(directory=str(STUDY_ASSETS)), name="study-assets")


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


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


def _load_run(run_id: str) -> tuple[Path, DialogueConfig, str]:
    safe = Path(run_id).name
    run_dir = RUNS / safe
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {safe}")
    cfg = config_from_mapping(_read_json(run_dir / "config.json", {}))
    prompt_path = run_dir / "prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else _default_prompt()
    return run_dir, cfg, prompt


def _save_inputs(run_dir: Path, cfg: DialogueConfig, prompt: str) -> None:
    _write_json(run_dir / "config.json", cfg.to_dict())
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    _write_json(
        run_dir / "run_manifest.json",
        {
            "config_hash": cfg.config_hash(),
            "prompt_hash": prompt_hash(prompt),
            "disposition_mode": cfg.disposition_mode,
            "backend": cfg.backend,
            "model": cfg.model,
            "bot_url": cfg.bot_url,
        },
    )


def _global_settings() -> tuple[DialogueConfig, str]:
    saved = OUTPUTS / "last_config.json"
    cfg = config_from_mapping(_read_json(saved, {})) if saved.is_file() else DialogueConfig()
    cfg.trim = "full"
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
    """Form values over ``base``. Settings with no control on the page keep the base value.

    ``allow_stub=None`` keeps the base value; the run page has no smoke-test box.
    """
    data = dict(form)
    data.pop("allow_stub", None)
    cfg = config_from_mapping(data, base)
    if allow_stub is not None:
        cfg.allow_stub = allow_stub
    cfg.trim = "full"
    return cfg


def _resolve_card_path(text: str) -> Path:
    """A card path. Backslashes count as separators, so a Windows-style line works on a Mac."""
    path = Path(text.strip().replace("\\", "/"))
    return path if path.is_absolute() else HERE / path


def _card_list(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    listed = _read_json(run_dir / "card_paths.json", [])
    paths = [Path(item) for item in listed]
    return load_card_paths(paths)


def _start(run_dir: Path, cfg: DialogueConfig, prompt: str) -> None:
    cards = _card_list(run_dir)
    preflight([card for _path, card in cards], cfg)
    if not run_in_background(execute_run, run_dir, cards, cfg, prompt):
        raise HTTPException(status_code=409, detail="A run is already in progress.")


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
    turns = build_chat_turns(data)
    chart = engagement_chart_payload(data)
    return templates.TemplateResponse(
        request,
        "session.html",
        {
            "data": data,
            "turns": turns,
            "chart": chart,
            "chart_json": pretty_json(chart),
            "checklist": data.get("clinical_checklist") or [],
            "extraction_history": data.get("extraction_history") or [],
            "orchestrator": data.get("orchestrator"),
            "orchestrator_history": data.get("orchestrator_history") or [],
            "disposition_history": data.get("disposition_history") or [],
            "factor_audit": data.get("factor_matching_audit"),
            "agent_trace": data.get("agent_trace"),
            "graph_traversal": data.get("graph_traversal"),
            "intake_traversal": data.get("intake_traversal"),
            "intake_history": data.get("intake_history") or [],
            "matched_factors": data.get("matched_factors") or [],
            "candidate_conditions": data.get("candidate_conditions") or [],
            "traversed_chunk_ids": data.get("traversed_chunk_ids") or [],
            "raw_json": pretty_json(
                {k: v for k, v in data.items() if not str(k).startswith("_")}
            ),
            "file_key": file_key,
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
    if sid:
        data = load_session_by_key(sid)
        if data:
            turns = build_chat_turns(data)
            activity = str(data.get("_activity_display") or "")
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "session_id": sid,
            "turns": turns,
            "activity": activity,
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
    if not text:
        return RedirectResponse(url=f"/chat?session_id={sid}", status_code=303)
    cfg = DialogueConfig()
    saved = OUTPUTS / "last_config.json"
    if saved.is_file():
        cfg = config_from_mapping(_read_json(saved, {}))
    payload = {
        "session_id": sid,
        "message": text,
        "triage_profile_id": "low_back",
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
    return RedirectResponse(url=f"/chat?session_id={sid}", status_code=303)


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
            when, sort_ts = _run_when(path, status)
            rows.append(
                {
                    "run_id": path.name,
                    "state": status.get("state") or "idle",
                    "cases": len(cases) if isinstance(cases, list) else 0,
                    "message": status.get("message") or "",
                    "when": when,
                    "sort_ts": sort_ts,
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
    loaded = load_card_paths(paths)
    stub_on = allow_stub.strip().lower() in {"1", "true", "on", "yes"}
    if "backend" in form or "prompt" in form:
        cfg = _form_config(form, allow_stub=stub_on, base=_global_settings()[0])
    else:
        cfg = DialogueConfig(allow_stub=stub_on)
        cfg.trim = "full"
    try:
        preflight([card for _path, card in loaded], cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    run_id = uuid.uuid4().hex[:12]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in loaded])
    prompt = str(form.get("prompt") or "") or _default_prompt()
    _save_inputs(run_dir, cfg, prompt)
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
            path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
            built.append((path, card))
        cfg, prompt = _global_settings()
        preflight([card for _path, card in built], cfg)
    except (CardError, ValueError, OSError) as exc:
        if run_dir is not None and run_dir.is_dir() and not (run_dir / "status.json").is_file():
            shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in built])
    _save_inputs(run_dir, cfg, prompt)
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
    cases = _read_json(run_dir / "cases.json", [])
    status = reconcile_run_status(run_dir)
    per_case = []
    if isinstance(cases, list):
        for row in cases:
            case_dir = run_dir / row.get("case_id", "")
            messages = (_read_json(case_dir / "raw_turns.json", {}) or {}).get("messages") or []
            arms: dict[str, dict[str, Any]] = {}
            if messages:
                for arm, label in ((1, "low"), (2, "medium"), (3, "high")):
                    shown = view_turns(messages, arm, trim="full", trim_n=cfg.trim_n)
                    words = sum(
                        word_count(str(turn.get("text") or ""))
                        + word_count(str(turn.get("reasoning") or ""))
                        for turn in shown
                    )
                    arms[label] = {"words": words, "read_minutes": round(words / 200, 2)}
            per_case.append(
                {
                    **row,
                    "metrics": _read_json(case_dir / "metrics.json", {}),
                    "qc": _read_json(case_dir / "qc.json", {}),
                    "arms": arms,
                }
            )
    if not isinstance(status, dict):
        status = {"state": "idle"}
    records = []
    for row in per_case:
        outcome = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
        suite_row = outcome.get("suite") if isinstance(outcome, dict) else None
        if isinstance(suite_row, dict):
            records.append(suite_row)
    suite = suite_summary(records) if records else None
    when, _sort_ts = _run_when(run_dir, status)
    return templates.TemplateResponse(
        request,
        "metrics.html",
        {
            "run_id": Path(run_id).name,
            "cfg": cfg.to_dict(),
            "prompt": prompt,
            "status": status,
            "run_when": when,
            "cases": per_case,
            "suite": suite,
            "card_files": [path.name for path, _card in _card_list(run_dir)],
            "busy": run_is_busy(),
            "patient_ready": patient_agent_available(),
            "bank_id": request.query_params.get("bank") or "",
        },
    )


@app.post("/runs/{run_id}/again")
async def run_again(run_id: str, request: Request) -> RedirectResponse:
    run_dir, saved_cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    prompt = str(form.get("prompt") or "")
    cfg = _form_config(form, allow_stub=None, base=saved_cfg)
    _save_inputs(run_dir, cfg, prompt)
    if str(form.get("action") or "") == "save_prompt":
        DEFAULT_PROMPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_PROMPT.write_text(prompt, encoding="utf-8")
        return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)
    _write_json(OUTPUTS / "last_config.json", cfg.to_dict())
    try:
        _start(run_dir, cfg, prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)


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
        preflight([card for _path, card in loaded], DialogueConfig(trim="full"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _write_json(run_dir / "card_paths.json", [str(path) for path, _card in loaded])
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)


@app.post("/runs/{run_id}/stage-a")
async def run_stage_a(run_id: str, request: Request) -> RedirectResponse:
    run_dir, saved_cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    prompt = str(form.get("prompt") or "")
    cfg = _form_config(form, allow_stub=True, base=saved_cfg)
    _save_inputs(run_dir, cfg, prompt)
    cards = _card_list(run_dir)
    if not cards:
        raise HTTPException(status_code=400, detail="This run has no cards.")
    _path, card = cards[0]

    def work() -> None:
        rows = stage_a(card, cfg, prompt)
        dest = EVALS / Path(run_id).name
        dest.mkdir(parents=True, exist_ok=True)
        _write_json(dest / "stage_a.json", rows)
        lines = ["temperature,reply_max_words,rep,over_cap_share,echo_rate,flesch,temperature_applied"]
        for row in rows:
            metrics = row["metrics"]
            lines.append(
                f"{row['temperature']},{row['reply_max_words']},{row['rep']},"
                f"{metrics.get('over_cap_share')},{metrics.get('echo_rate')},"
                f"{metrics.get('flesch')},{row['temperature_applied']}"
            )
        (dest / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (dest / "report.md").write_text(
            f"# Stage A\n\n{len(rows)} cells for `{card.get('case_id')}`.\n",
            encoding="utf-8",
        )

    if not run_in_background(work):
        raise HTTPException(status_code=409, detail="A run is already in progress.")
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)


@app.post("/runs/{run_id}/stage-b")
async def run_stage_b(run_id: str, request: Request) -> RedirectResponse:
    """Best two or three Stage A settings, live, on three pilot cards that are not the bank."""
    run_dir, saved_cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    prompt = str(form.get("prompt") or "")
    cfg = _form_config(form, allow_stub=True, base=saved_cfg)
    _save_inputs(run_dir, cfg, prompt)
    rows = _read_json(EVALS / Path(run_id).name / "stage_a.json", [])
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=400, detail="Run Stage A before Stage B.")
    ranked = top_stage_a(rows, limit=3)
    if len(ranked) < 2:
        raise HTTPException(status_code=400, detail="Stage A needs at least two different settings.")
    pilot_paths = [_resolve_card_path(line.strip()) for line in str(form.get("pilot_cards") or "").splitlines() if line.strip()]
    pilot = load_card_paths(pilot_paths)
    if len(pilot) != 3:
        raise HTTPException(status_code=400, detail="Stage B needs exactly 3 pilot cards.")
    bank_ids = {str(card.get("case_id")) for _path, card in _card_list(run_dir)}
    overlap = [str(card.get("case_id")) for _path, card in pilot if str(card.get("case_id")) in bank_ids]
    if overlap:
        raise HTTPException(status_code=400, detail="Pilot cards must not be the bank cards.")

    def work() -> None:
        dest = EVALS / Path(run_id).name / "stage_b"
        summary = []
        for spec in ranked:
            local = DialogueConfig(
                **{
                    **cfg.to_dict(),
                    "temperature": spec["temperature"],
                    "reply_max_words": int(spec["reply_max_words"]),
                    "attempts": 1,
                    "allow_stub": True,
                }
            )
            label = f"t{spec['temperature']}_w{spec['reply_max_words']}"
            sub = dest / label
            execute_run(sub, pilot, local, prompt)
            summary.append({"label": label, **spec, "status": _read_json(sub / "status.json", {})})
        _write_json(dest / "comparison.json", summary)

    if not run_in_background(work):
        raise HTTPException(status_code=409, detail="A run is already in progress.")
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)


@app.post("/runs/{run_id}/review")
async def save_review(run_id: str, request: Request) -> RedirectResponse:
    run_dir, _cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    case_id = str(form.get("case_id") or "").strip()
    path = run_dir / "review.csv"
    header = "case_id,sounds_like_person,clinician\n"
    if not path.is_file():
        path.write_text(header, encoding="utf-8")
    line = f"{case_id},{str(form.get('sounds_like_person') or '').strip()},{str(form.get('clinician') or '').strip()}\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics", status_code=303)


@app.get("/runs/{run_id}/{case_id}/file/{name}")
def download_arm_file(run_id: str, case_id: str, name: str) -> FileResponse:
    allowed = {
        "arm1_low.html",
        "arm2_med.html",
        "arm3_high.html",
        "arm1_low.txt",
        "arm2_med.txt",
        "arm3_high.txt",
        "cytoscape-3.30.4.min.js",
        "tri_back_cytoscape.js",
        "graph_inline.js",
    }
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown file.")
    run_dir, _cfg, _prompt = _load_run(run_id)
    path = run_dir / Path(case_id).name / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not written yet.")
    return FileResponse(path, filename=name)


@app.get("/runs/{run_id}/{case_id}/arm/{arm}", response_class=HTMLResponse)
def arm_page(request: Request, run_id: str, case_id: str, arm: int) -> HTMLResponse:
    if arm not in ARM_LABELS:
        raise HTTPException(status_code=404, detail="Arm must be 1, 2, or 3.")
    run_dir, cfg, _prompt = _load_run(run_id)
    status = reconcile_run_status(run_dir)
    if not isinstance(status, dict):
        status = {}
    when, _sort_ts = _run_when(run_dir, status)
    case_dir = run_dir / Path(case_id).name
    payload = _read_json(case_dir / "raw_turns.json", {})
    messages = payload.get("messages") or []
    turns = view_turns(messages, arm, trim="full", trim_n=cfg.trim_n)
    session_id = (_read_json(case_dir / "selected.json", {}) or {}).get("session_id") or ""
    session = load_session_by_key(session_id) if session_id else None
    if session:
        paired = [t for t in build_chat_turns(session) if t.get("assistant") is not None]
        bot_turns = [t for t in turns if t.get("role") == "chatbot"]
        for view, pair in zip(bot_turns, paired):
            view["hover"] = pair
    return templates.TemplateResponse(
        request,
        "arm.html",
        {
            "run_id": Path(run_id).name,
            "run_when": when,
            "case_id": Path(case_id).name,
            "arm": arm,
            "arm_label": ARM_LABELS[arm],
            "turns": turns,
            "session_id": session_id,
            "metrics": _read_json(case_dir / "metrics.json", {}),
            "selected": _read_json(case_dir / "selected.json", {}),
            "qc": _read_json(case_dir / "qc.json", {}),
        },
    )


@app.post("/runs/{run_id}/freeze")
async def freeze(run_id: str, request: Request) -> RedirectResponse:
    run_dir, _cfg, _prompt = _load_run(run_id)
    form = dict(await request.form())
    known = _read_json(run_dir / "cases.json", [])
    case_ids = []
    reviewers = []
    if isinstance(known, list):
        for row in known:
            case_id = str(row.get("case_id") or "")
            if str(form.get(f"case_{case_id}") or "") in {"on", "true", "1", "yes"}:
                case_ids.append(case_id)
                reviewers.append(
                    (
                        str(form.get(f"reviewer_a_{case_id}") or ""),
                        str(form.get(f"reviewer_b_{case_id}") or ""),
                    )
                )
    bank_id = uuid.uuid4().hex[:8]
    try:
        freeze_bank(run_dir, case_ids, reviewers, BANKS / bank_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{Path(run_id).name}/metrics?bank={bank_id}", status_code=303)
