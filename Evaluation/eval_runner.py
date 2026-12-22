"""Run patient-agent dialogues against TRI-BACK and score them.

The patient model lives in ``patient_agent/`` inside this folder. This module only drives it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bot_auth import bot_api_key, chat_headers
from eval_config import DialogueConfig
from eval_metrics import (
    dialogue_record,
    invention_fail,
    score_dialogue,
    summarize_case_interventions,
    too_long,
)
from eval_render import cross_arm_qc, write_arm_files
from session_index import resolve_session_path

_PATIENT = Path(__file__).resolve().parent / "patient_agent"
if str(_PATIENT) not in sys.path:
    sys.path.insert(0, str(_PATIENT))

FROZEN_PERSONA = {
    "personality": "neutral",
    "language_proficiency": "advanced",
    "medical_history_recall": "high_recall",
    "cognitive_confusion": "normal",
}
REMOVED_HIDDEN = (
    "objective_for_bot",
    "physical_exam_if_any",
    "test_results_if_any",
    "correct_diagnosis",
)

BOT_WAKE_SECONDS = 180
_BOT_POLL_SECONDS = 5.0

_lock = threading.Lock()
_running = False
_active_run: Path | None = None
_ORPHAN_MESSAGE = "The evaluation server stopped before this run finished."


def patient_agent_available() -> bool:
    return (_PATIENT / "lib" / "patient.py").is_file()


def wait_for_bot(client: Any, *, seconds: float = BOT_WAKE_SECONDS, poll: float = _BOT_POLL_SECONDS) -> bool:
    """Poll ``/ready``. A hosted bot that was asleep can take minutes to warm up."""
    deadline = time.monotonic() + seconds
    while True:
        if client.ready():
            return True
        if time.monotonic() + poll > deadline:
            return False
        time.sleep(poll)


def preflight(cards: list[dict[str, Any]], cfg: DialogueConfig) -> None:
    count = len(cards)
    if count < 1 or count > 99:
        raise ValueError(f"Need 1 to 99 cards, got {count}.")
    for card in cards:
        _check_card(card, cfg)


def _check_card(card: dict[str, Any], cfg: DialogueConfig) -> None:
    actor = card.get("Patient_Actor") or {}
    persona = actor.get("persona") or {}
    if persona != FROZEN_PERSONA and not cfg.allow_persona_override:
        raise ValueError(
            f"{card.get('case_id')}: persona must be the frozen default "
            "(neutral, advanced, high recall, normal)."
        )
    blob = json.dumps(card)
    for key in REMOVED_HIDDEN:
        if key in (card.get("Hidden") or {}) or key in blob:
            raise ValueError(f"{card.get('case_id')}: removed field {key} is on the card.")
    conversion = str(card.get("conversion") or "")
    if "stub" in conversion and not cfg.allow_stub:
        raise ValueError(
            f"{card.get('case_id')}: stub card. Mark the run as a smoke test to allow it."
        )


def load_card_paths(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    found: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        if path.is_dir():
            files = sorted(path.glob("*.json"))
        else:
            files = [path]
        for file in files:
            card = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(card, dict) and "Patient_Actor" in card:
                found.append((file, card))
    return found


class SequenceClient:
    """Fake bot: each chat() returns the next scripted payload."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.index = 0
        self.calls: list[str] = []

    def chat(self, session_id: str, message: str, **_kwargs: Any) -> Any:
        from lib.tri_back import BotTurn

        self.calls.append(message)
        if self.index >= len(self.payloads):
            raw = {"response": "", "question_mode": False}
        else:
            raw = self.payloads[self.index]
            self.index += 1
        return BotTurn(
            response=str(raw.get("response") or ""),
            question_mode=bool(raw.get("question_mode")),
            coverage_ready=bool(raw.get("coverage_ready")),
            escalated=bool(raw.get("escalated")),
            raw=raw,
            disposition_turn=bool(raw.get("disposition_turn")),
            closing_prompt=bool(raw.get("closing_prompt")),
            questions_asked=int(raw.get("questions_asked") or 0),
        )

    def should_stop(self, turn: Any) -> bool:
        from lib.tri_back import classify_turn

        return classify_turn(turn.raw) in {"disposition", "escalation"}


def run_attempt(
    card: dict[str, Any],
    cfg: DialogueConfig,
    *,
    client: Any,
    prompt_text: str,
    attempt: int,
    session_id: str | None = None,
) -> dict[str, Any]:
    from lib.patient import PatientAgent, make_backend
    from lib.gates import summarize_flags
    from lib.tri_back import classify_turn

    actor = card.get("Patient_Actor") or {}
    backend = make_backend(
        cfg.backend,
        actor,
        model=cfg.model or None,
        temperature=cfg.temperature,
        max_output_tokens=cfg.max_output_tokens,
        thinking_level=cfg.thinking_level,
        seed=cfg.seed,
        send_temperature=cfg.send_temperature,
    )
    agent = PatientAgent(card, backend, prompt_text=prompt_text)
    case_id = str(card.get("case_id") or "case")
    session_id = session_id or f"pa_{case_id}_a{attempt}_{uuid.uuid4().hex[:8]}"
    messages: list[dict[str, Any]] = []
    intro_text = (cfg.intro_message or "").strip()
    if intro_text:
        messages.append(_intro_message(intro_text))
        opening = agent.reply(intro_text)
        messages.append({"role": "patient", "text": opening})
    else:
        opening = agent.opening()
        messages.append({"role": "patient", "text": opening})
    # Wall clock starts when the first patient message is posted, and stops
    # when the loop returns the disposition or the dialogue stops early.
    started = time.perf_counter()
    bot = client.chat(
        session_id,
        opening,
        disposition_mode=cfg.disposition_mode,
        triage_profile_id=cfg.triage_profile_id,
    )
    messages.append(_bot_message(bot))
    turns = 1
    recent: list[str] = []
    fail_reason: str | None = None
    while turns < cfg.max_turns and not client.should_stop(bot) and fail_reason is None:
        kind = classify_turn(bot.raw)
        if kind == "failure":
            fail_reason = "failure"
            break
        if kind == "dormant":
            fail_reason = "dormant_before_advice"
            break
        recent.append(bot.response)
        window = recent[-cfg.stall_repeat_limit :]
        if len(window) >= cfg.stall_repeat_limit and len(set(window)) == 1:
            fail_reason = "stall"
            break
        reply = _bounded_reply(agent, bot.response, cfg)
        messages.append({"role": "patient", "text": reply, "over_cap": too_long(
            reply, max_sentences=cfg.reply_max_sentences, max_words=cfg.reply_max_words
        )})
        bot = client.chat(
            session_id,
            reply,
            disposition_mode=cfg.disposition_mode,
            triage_profile_id=cfg.triage_profile_id,
        )
        messages.append(_bot_message(bot))
        turns += 1
    if fail_reason is None and not client.should_stop(bot):
        fail_reason = "max_turns"
    kind = classify_turn(bot.raw)
    duration_sec = time.perf_counter() - started
    patient_turns = [m["text"] for m in messages if m["role"] == "patient"]
    gates = summarize_flags(patient_turns, card)
    if any(m.get("over_cap") for m in messages if m["role"] == "patient"):
        gates["flags"].append({"turn_index": -1, "flags": ["reply_too_long"], "text": ""})
        gates["n_flagged"] = len(gates["flags"])
        gates["pass"] = False
    hidden = card.get("Hidden") or {}
    metrics = score_dialogue(
        messages,
        max_sentences=cfg.reply_max_sentences,
        max_words=cfg.reply_max_words,
        gate_flags=gates["flags"],
        fail_reason=fail_reason,
        must_elicit=list(hidden.get("must_elicit") or []),
        reference_disposition=str(hidden.get("reference_disposition") or ""),
    )
    reached = kind in {"disposition", "escalation"} and fail_reason is None
    usage_fn = getattr(backend, "usage_totals", None)
    patient_usage = usage_fn() if callable(usage_fn) else None
    metrics["suite"] = dialogue_record(
        case_id=case_id,
        messages=messages,
        gold_condition=str(hidden.get("red_flag_condition") or ""),
        gold_disposition=str(hidden.get("reference_disposition") or ""),
        duration_sec=duration_sec,
        patient_usage=patient_usage,
        reached_disposition=reached,
    )
    return {
        "session_id": session_id,
        "attempt": attempt,
        "messages": messages,
        "gates": gates,
        "metrics": metrics,
        "fail_reason": fail_reason,
        "reached_disposition": reached,
        "pass": bool(reached and gates["pass"]),
        "temperature_applied": bool(getattr(backend, "temperature_applied", False)),
        "model": getattr(backend, "model", cfg.backend),
    }


def _intro_message(text: str) -> dict[str, Any]:
    """Study-local canned intro bubble (never posted to POST /api/v1/chat)."""
    return {
        "role": "chatbot",
        "text": text,
        "kind": "intro",
        "raw": {
            "response": text,
            "question_mode": False,
            "intro": True,
            "message_id": "msg_intro",
        },
    }


def _bot_message(bot: Any) -> dict[str, Any]:
    from lib.tri_back import classify_turn

    raw = dict(bot.raw or {})
    message: dict[str, Any] = {
        "role": "chatbot",
        "text": bot.response,
        "kind": classify_turn(raw),
        "raw": raw,
    }
    if "agent_below_floor_clamped" in raw:
        message["agent_below_floor_clamped"] = bool(raw.get("agent_below_floor_clamped"))
    if "turn_interventions" in raw:
        message["turn_interventions"] = raw.get("turn_interventions")
    return message


def _bounded_reply(agent: Any, bot_message: str, cfg: DialogueConfig) -> str:
    target = cfg.reply_max_words
    best: str | None = None
    best_key: tuple[int, int] | None = None
    for _candidate in range(max(1, cfg.n_candidates)):
        text = ""
        for _try in range(cfg.turn_retries + 1):
            text = agent.complete_user(bot_message)
            if not too_long(
                text,
                max_sentences=cfg.reply_max_sentences,
                max_words=cfg.reply_max_words,
            ):
                break
        over = too_long(
            text,
            max_sentences=cfg.reply_max_sentences,
            max_words=cfg.reply_max_words,
        )
        distance = abs(len(re.findall(r"\S+", text)) - target)
        key = (1 if over else 0, distance)
        if best is None or best_key is None or key < best_key:
            best = text
            best_key = key
    chosen = best or ""
    agent.history_lines.append(f"Chatbot: {bot_message}")
    agent.history_lines.append(f"Patient: {chosen}")
    return chosen


def process_alive(pid: int) -> bool:
    """True when ``pid`` is a running process. A dead pid must not keep a run open."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        # os.kill(pid, 0) raises WinError 87 for every other process, alive or not.
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if handle:
            kernel.CloseHandle(handle)
            return True
        # Access denied means the process exists and this user cannot open it.
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _write_status(path: Path, **fields: Any) -> None:
    """Merge a status update. The first running write stamps ``started_at``."""
    from datetime import datetime, timezone

    current: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            current = loaded
    now = datetime.now(timezone.utc).isoformat()
    state = fields.get("state")
    if state == "running":
        if not current.get("started_at"):
            fields.setdefault("started_at", now)
        fields["owner_pid"] = os.getpid()
    if state in {"done", "error"}:
        fields.setdefault("finished_at", now)
    current.update(fields)
    _write_json(path, current)


def reconcile_run_status(run_dir: Path) -> dict[str, Any]:
    """Close a ``running`` status whose worker is gone, so the page can leave the bar.

    A run lives in a daemon thread of one server process. Restarting that process
    used to leave ``status.json`` on ``running`` and the progress page polling forever.
    """
    path = run_dir / "status.json"
    status: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            status = loaded
    if status.get("state") != "running":
        return status
    owner = status.get("owner_pid")
    owned_here = (
        isinstance(owner, int)
        and not isinstance(owner, bool)
        and owner == os.getpid()
        and _active_run is not None
        and _active_run == run_dir.resolve()
    )
    owned_elsewhere = (
        isinstance(owner, int)
        and not isinstance(owner, bool)
        and owner != os.getpid()
        and process_alive(owner)
    )
    if owned_here or owned_elsewhere:
        return status
    _write_status(
        path,
        state="error",
        done=status.get("done") or 0,
        total=status.get("total") or 0,
        message=_ORPHAN_MESSAGE,
    )
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return status
    return loaded if isinstance(loaded, dict) else status


def execute_run(
    run_dir: Path,
    cards: list[tuple[Path, dict[str, Any]]],
    cfg: DialogueConfig,
    prompt_text: str,
    *,
    client_factory: Any = None,
) -> None:
    """Run every card. ``client_factory(card)`` supplies the bot client (tests)."""
    global _active_run
    resolved = run_dir.resolve()
    previous = _active_run
    _active_run = resolved
    try:
        _execute_run(run_dir, cards, cfg, prompt_text, client_factory=client_factory)
    finally:
        if _active_run == resolved:
            _active_run = previous


def _merge_run_manifest(run_dir: Path, patch: dict[str, Any]) -> None:
    """Merge ``patch`` into ``run_dir/run_manifest.json`` (creating it if absent)."""
    path = run_dir / "run_manifest.json"
    current: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            current = loaded
    current.update(patch)
    _write_json(path, current)


def _execute_run(
    run_dir: Path,
    cards: list[tuple[Path, dict[str, Any]]],
    cfg: DialogueConfig,
    prompt_text: str,
    *,
    client_factory: Any = None,
) -> None:
    from lib.tri_back import TriBackClient

    status_path = run_dir / "status.json"
    _write_status(status_path, state="running", done=0, total=len(cards), message="")
    manifest_cards = []
    try:
        bot_prov: dict[str, Any] | None = None
        probe_client: Any = None
        if client_factory is None:
            client = TriBackClient(
                base_url=cfg.bot_url,
                api_key=bot_api_key() or None,
                auth_headers=chat_headers(cfg.bot_url),
                timeout=300.0,
            )
            _write_status(status_path, state="running", message="Waking the bot")
            if not wait_for_bot(client):
                raise RuntimeError(
                    f"Bot is not ready at {cfg.bot_url}/ready after {BOT_WAKE_SECONDS} seconds"
                )
            _write_status(status_path, state="running", message="")
            bot_prov = client.fetch_provenance()
        else:
            probe_card = cards[0][1] if cards else {}
            probe_client = client_factory(probe_card)
            fetch_fn = getattr(probe_client, "fetch_provenance", None)
            if callable(fetch_fn):
                try:
                    fetched = fetch_fn()
                    bot_prov = fetched if isinstance(fetched, dict) else None
                except Exception:  # noqa: BLE001 — provenance snapshot must not block eval
                    bot_prov = None
        _merge_run_manifest(
            run_dir,
            {
                "bot_provenance": bot_prov,
                "bot_provenance_captured_at": datetime.now(timezone.utc).isoformat(),
                "ablation_toggles": (bot_prov or {}).get("config_toggles") or {},
            },
        )
        for index, (path, card) in enumerate(cards, start=1):
            case_id = str(card.get("case_id") or path.stem)
            case_dir = run_dir / _safe(case_id)
            case_dir.mkdir(parents=True, exist_ok=True)
            selected = None
            last = None
            for attempt in range(1, cfg.attempts + 1):
                if client_factory is None:
                    bot_client = TriBackClient(
                        base_url=cfg.bot_url,
                        api_key=bot_api_key() or None,
                        auth_headers=chat_headers(cfg.bot_url),
                        timeout=300.0,
                    )
                elif probe_client is not None:
                    bot_client = probe_client
                    probe_client = None
                else:
                    bot_client = client_factory(card)
                result = run_attempt(
                    card,
                    cfg,
                    client=bot_client,
                    prompt_text=prompt_text,
                    attempt=attempt,
                )
                attempt_dir = case_dir / f"attempt_{attempt:02d}"
                attempt_dir.mkdir(parents=True, exist_ok=True)
                _write_json(attempt_dir / "raw_turns.json", {"messages": result["messages"]})
                _copy_session(result["session_id"], attempt_dir / "bot_session.json")
                _write_json(attempt_dir / "gates.json", result["gates"])
                _write_json(attempt_dir / "metrics.json", result["metrics"])
                last = result
                if cfg.selection == "best_score":
                    if selected is None or _better(result, selected):
                        selected = result
                elif result["pass"]:
                    selected = result
                    break
            chosen = selected or last
            if chosen is None:
                continue
            if cfg.selection == "first_passing" and selected is not None:
                chosen = selected
            judge = judge_transcript(card, chosen["messages"], cfg)
            chosen["metrics"]["judge"] = judge
            if judge.get("red_flag_invention"):
                chosen["pass"] = False
                chosen["gates"]["pass"] = False
            qc = cross_arm_qc(chosen["messages"])
            chosen_session = _load_attempt_session(
                case_dir, int(chosen.get("attempt") or 1), str(chosen.get("session_id") or "")
            )
            if chosen_session is not None and isinstance(chosen["metrics"].get("suite"), dict):
                chosen["metrics"]["suite"]["interventions"] = summarize_case_interventions(
                    chosen["messages"],
                    session=chosen_session,
                )
            write_arm_files(case_dir, chosen["messages"], session=chosen_session)
            _write_json(case_dir / "qc.json", qc)
            _write_json(case_dir / "metrics.json", chosen["metrics"])
            _write_json(
                case_dir / "selected.json",
                {
                    "attempt": chosen["attempt"],
                    "pass": chosen["pass"],
                    "fail_reason": chosen["fail_reason"],
                    "session_id": chosen["session_id"],
                    "why": (
                        "best score across attempts"
                        if cfg.selection == "best_score"
                        else "first passing attempt"
                        if chosen["pass"]
                        else "no passing attempt; last one kept"
                    ),
                },
            )
            _write_json(case_dir / "raw_turns.json", {"messages": chosen["messages"]})
            manifest_cards.append(
                {
                    "case_id": case_id,
                    "card_path": str(path),
                    "pass": chosen["pass"],
                    "attempt": chosen["attempt"],
                    "session_id": chosen["session_id"],
                }
            )
            _write_status(
                status_path,
                state="running",
                done=index,
                total=len(cards),
                message=case_id,
            )
        _write_json(run_dir / "cases.json", manifest_cards)
        _write_status(
            status_path,
            state="done",
            done=len(cards),
            total=len(cards),
            message="",
        )
    except Exception as exc:  # noqa: BLE001 — surface the failure on the status the page polls
        _write_status(
            status_path,
            state="error",
            done=0,
            total=len(cards),
            message=f"{type(exc).__name__}: {exc}",
            trace=traceback.format_exc(),
        )


def run_in_background(target: Any, /, *args: Any, **kwargs: Any) -> bool:
    """Start ``target`` if no run is in progress. False when one is already going.

    A dialogue run (``Path``, card list, ...) is marked ``running`` before this
    returns, so the metrics page already has a progress bar when the browser
    follows the redirect. The worker used to write that status only after the
    page had rendered the idle state, and nothing polled it again.
    """
    global _running, _active_run
    run_dir: Path | None = None
    total = 0
    if (
        args
        and isinstance(args[0], Path)
        and len(args) >= 2
        and isinstance(args[1], list)
    ):
        run_dir = args[0]
        total = len(args[1])
    with _lock:
        if _running:
            return False
        _running = True
        if run_dir is not None:
            _active_run = run_dir.resolve()
    if run_dir is not None:
        _write_status(
            run_dir / "status.json",
            state="running",
            done=0,
            total=total,
            message="",
        )

    def work() -> None:
        global _running, _active_run
        try:
            target(*args, **kwargs)
        finally:
            with _lock:
                _running = False
                if run_dir is not None and _active_run == run_dir.resolve():
                    _active_run = None

    threading.Thread(target=work, daemon=True).start()
    return True


def run_is_busy() -> bool:
    with _lock:
        return _running


def _better(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return _rank(left) < _rank(right)


def _rank(result: dict[str, Any]) -> tuple:
    metrics = result.get("metrics") or {}
    return (
        0 if result.get("pass") else 1,
        0 if metrics.get("reached_disposition") else 1,
        metrics.get("over_cap_share") or 0,
        metrics.get("echo_rate") or 0,
        metrics.get("unknown_repeat") or 0,
    )


def _copy_session(session_id: str, dest: Path) -> None:
    source = resolve_session_path(session_id)
    if source is not None and source.is_file():
        shutil.copyfile(source, dest)


def _load_attempt_session(case_dir: Path, attempt: int, session_id: str) -> dict[str, Any] | None:
    candidates: list[Path] = [case_dir / f"attempt_{attempt:02d}" / "bot_session.json"]
    if session_id:
        resolved = resolve_session_path(session_id)
        if resolved is not None:
            candidates.append(resolved)
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(loaded, dict):
                return loaded
    return None


def _safe(case_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", case_id) or "case"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def judge_transcript(card: dict[str, Any], messages: list[dict[str, Any]], cfg: DialogueConfig) -> dict[str, Any]:
    """Separate model call. Failure here is recorded, not raised."""
    if not cfg.judge or cfg.backend == "echo":
        return {"status": "skipped"}
    patient_turns = [m["text"] for m in messages if m.get("role") == "patient"]
    actor = json.dumps(card.get("Patient_Actor") or {}, ensure_ascii=False)
    system = (
        "You check whether a simulated patient invented facts. "
        "Reply with JSON only: {\"claims\": [{\"text\": string, \"label\": "
        "\"supported_by_card\"|\"unknown_ok\"|\"invented\"}]}."
    )
    user = "CARD\n" + actor + "\n\nREPLIES\n" + "\n".join(f"- {t}" for t in patient_turns)
    try:
        from lib.patient import make_backend

        backend = make_backend(
            "vertex" if cfg.backend == "vertex" else cfg.backend,
            card.get("Patient_Actor") or {},
            model=cfg.model or None,
            temperature=0.0,
            max_output_tokens=800,
            send_temperature=False,
        )
        raw = backend.complete(system, user)
        start = raw.find("{")
        end = raw.rfind("}")
        parsed = json.loads(raw[start : end + 1]) if start >= 0 else {"claims": []}
        parsed["status"] = "ok"
        parsed["red_flag_invention"] = invention_fail(parsed)
        return parsed
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
