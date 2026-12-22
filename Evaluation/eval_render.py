"""Render one captured dialogue three ways, using the study app's arm code."""

from __future__ import annotations

import hashlib
import html
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from eval_metrics import disposition_band

_REPO = Path(__file__).resolve().parents[1]
_STUDY = _REPO / "prototypes" / "tri_back_study_app"
if str(_STUDY) not in sys.path:
    sys.path.insert(0, str(_STUDY))

from tri_back_study_app.adapters.http_client import chat_turn_from_payload  # noqa: E402
from tri_back_study_app.adapters.presentation import apply_arm_presentation  # noqa: E402
from tri_back_study_app.graph import (  # noqa: E402
    arm3_graph_json,
    build_reasoning_steps,
    parse_traversal_payload,
    reasoning_text,
)

ARM_NAMES = {1: "arm1_low", 2: "arm2_med", 3: "arm3_high"}
ARM_LABELS = {1: "Low", 2: "Medium", 3: "High"}


def _extract_agent_triage_reason(
    raw: dict[str, Any], session: dict[str, Any] | None
) -> str:
    brief = raw.get("disposition_brief")
    if isinstance(brief, dict):
        reason = str(brief.get("agent_triage_reason") or "").strip()
        if reason:
            return reason
    if isinstance(session, dict):
        disp_hist = session.get("disposition_history") or []
        if disp_hist and isinstance(disp_hist[-1], dict):
            sess_brief = disp_hist[-1].get("disposition_brief")
            if isinstance(sess_brief, dict):
                reason = str(sess_brief.get("agent_triage_reason") or "").strip()
                if reason:
                    return reason
    return ""


def _decide_thought_from_trace(trace: Any) -> str:
    if not isinstance(trace, dict):
        return ""
    direct = str(trace.get("decide_thought") or "").strip()
    if direct:
        return direct
    for step in trace.get("steps") or ():
        if isinstance(step, dict) and str(step.get("status") or "") == "decide":
            thought = str(step.get("thought") or "").strip()
            if thought:
                return thought
    return ""


def _extract_final_decide_thought(
    raw: dict[str, Any], session: dict[str, Any] | None
) -> str:
    for candidate in (
        raw.get("decide_thought"),
        _decide_thought_from_trace(raw.get("agent_trace")),
    ):
        text = str(candidate or "").strip()
        if text:
            return text
    if isinstance(session, dict):
        disp_hist = session.get("disposition_history") or []
        if disp_hist and isinstance(disp_hist[-1], dict):
            last_disp = disp_hist[-1]
            for candidate in (
                last_disp.get("decide_thought"),
                _decide_thought_from_trace(last_disp.get("agent_trace")),
            ):
                text = str(candidate or "").strip()
                if text:
                    return text
        root_thought = _decide_thought_from_trace(session.get("agent_trace"))
        if root_thought:
            return root_thought
    return ""


def session_graph_json(
    graph_traversal: dict[str, Any] | None,
    *,
    session: dict[str, Any] | None = None,
) -> str:
    """Serialize a session's ``graph_traversal`` dict into the Cytoscape payload JSON."""
    if not isinstance(graph_traversal, dict) or not graph_traversal:
        return ""
    trace = parse_traversal_payload(graph_traversal)
    if not trace:
        return ""
    sess = session if isinstance(session, dict) else {}
    return (
        arm3_graph_json(
            trace,
            default_style="basic",
            allow_style_switch=True,
            intake_history=sess.get("intake_history"),
            extraction_history=sess.get("extraction_history"),
            factor_states=sess.get("factor_states"),
        )
        or ""
    )


def present_message(
    raw: dict[str, Any],
    arm: int,
    *,
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_dict = raw or {}
    turn = chat_turn_from_payload(raw_dict)
    apply_arm_presentation(
        turn,
        arm,
        graph_default_style="basic",
        graph_allow_switch=True,
    )
    kind = _kind(raw_dict)
    sess = session if isinstance(session, dict) else {}
    intake_hist = sess.get("intake_history") or raw_dict.get("intake_history")
    extract_hist = sess.get("extraction_history") or raw_dict.get("extraction_history")
    factor_states = sess.get("factor_states") or raw_dict.get("factor_states")

    if (
        arm == 2
        and kind == "disposition"
        and not turn.question_mode
        and not turn.closing_prompt
        and not raw_dict.get("reasoning_steps")
    ):
        final_thought = _extract_final_decide_thought(raw_dict, sess)
        triage_reason = _extract_agent_triage_reason(raw_dict, sess)
        if not turn.reasoning_steps or intake_hist or final_thought or triage_reason:
            trace = parse_traversal_payload(turn.graph_traversal)
            hydrated = build_reasoning_steps(
                trace,
                llm_steps=(
                    turn.reasoning_steps
                    if not (intake_hist or final_thought or triage_reason)
                    else None
                ),
                intake_history=intake_hist,
                final_decide_thought=final_thought,
                agent_triage_reason=triage_reason,
            )
            if hydrated:
                turn.reasoning_steps = hydrated
                turn.reasoning_text = reasoning_text(trace, llm_steps=hydrated) or None

    if arm == 3 and turn.has_graph and (intake_hist or extract_hist or factor_states):
        trace = parse_traversal_payload(turn.graph_traversal)
        if trace is not None:
            rebuilt = arm3_graph_json(
                trace,
                default_style="basic",
                allow_style_switch=True,
                intake_history=intake_hist,
                extraction_history=extract_hist,
                factor_states=factor_states,
            )
            if rebuilt:
                turn.graph_json = rebuilt

    return {
        "text": turn.response,
        "reasoning": turn.reasoning_text or "",
        "reasoning_steps": list(turn.reasoning_steps or []),
        "graph_json": turn.graph_json or "",
        "has_graph": bool(turn.has_graph),
        "kind": kind,
    }


def _kind(raw: dict[str, Any]) -> str:
    if raw.get("intro"):
        return "intro"
    if raw.get("escalated"):
        return "escalation"
    if raw.get("closing_prompt"):
        return "closing_prompt"
    if raw.get("disposition_turn"):
        return "disposition"
    if raw.get("question_mode"):
        return "question"
    return "other"


def view_turns(
    messages: list[dict[str, Any]],
    arm: int,
    *,
    session: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    view: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "patient":
            view.append(
                {
                    "role": "patient",
                    "text": str(message.get("text") or ""),
                    "kind": "patient",
                }
            )
            continue
        if message.get("kind") == "intro" or (
            isinstance(message.get("raw"), dict) and message["raw"].get("intro")
        ):
            view.append(
                {
                    "role": "chatbot",
                    "text": str(message.get("text") or ""),
                    "reasoning": "",
                    "reasoning_steps": [],
                    "graph_json": "",
                    "has_graph": False,
                    "kind": "intro",
                }
            )
            continue
        presented = present_message(
            message.get("raw") or {"response": message.get("text") or ""},
            arm,
            session=session,
        )
        presented["role"] = "chatbot"
        view.append(presented)
    return view


def cross_arm_qc(messages: list[dict[str, Any]]) -> dict[str, Any]:
    arms = {arm: view_turns(messages, arm) for arm in (1, 2, 3)}
    patient_ok = True
    question_ok = True
    for arm in (2, 3):
        left = [t["text"] for t in arms[1] if t["role"] == "patient"]
        right = [t["text"] for t in arms[arm] if t["role"] == "patient"]
        if left != right:
            patient_ok = False
        q1 = [t["text"] for t in arms[1] if t.get("kind") == "question"]
        qn = [t["text"] for t in arms[arm] if t.get("kind") == "question"]
        if q1 != qn:
            question_ok = False
    advice = {
        arm: " ".join(t["text"] for t in turns if t.get("kind") == "disposition")
        for arm, turns in arms.items()
    }
    full_band = disposition_band(advice[2] or advice[3] or advice[1])
    short_band = disposition_band(advice[1])
    band_ok = full_band == short_band
    reasoning_only_advice = all(
        (not t.get("reasoning")) or t.get("kind") == "disposition" for t in arms[2]
    )
    graph_only_non_question = all(
        (not t.get("has_graph")) or t.get("kind") != "question" for t in arms[3]
    )
    return {
        "patient_turns_match": patient_ok,
        "question_turns_match": question_ok,
        "disposition_band": {"full": full_band, "arm1": short_band, "match": band_ok},
        "arm2_reasoning_only_on_advice": reasoning_only_advice,
        "arm3_graph_not_on_questions": graph_only_non_question,
        "pass": patient_ok
        and question_ok
        and band_ok
        and reasoning_only_advice
        and graph_only_non_question,
    }


def _render_reasoning_cards_html(steps: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    for idx, step in enumerate(steps, start=1):
        title = html.escape(str(step.get("title") or f"Step {idx}"))
        summary = html.escape(str(step.get("summary") or ""))
        cards.append(
            '<div class="reasoning-step-card">'
            f'<div class="reasoning-step-badge">{idx}</div>'
            '<div class="reasoning-step-body">'
            f'<div class="reasoning-step-title">{title}</div>'
            f'<div class="reasoning-step-summary">{summary}</div>'
            "</div>"
            "</div>"
        )
    return (
        '<div class="reasoning-panel">'
        '<div class="reasoning-heading">How we arrived at this recommendation</div>'
        f'<div class="reasoning-timeline">{"".join(cards)}</div>'
        '<div class="reasoning-disclaimer">'
        "This summary explains how your answers guided the recommendation above "
        "and is not a medical diagnosis."
        "</div>"
        "</div>"
    )


def standalone_html(turns: list[dict[str, Any]], *, title: str, arm: int) -> str:
    """Rater file. No session ids, timestamps, or the session-lab hover."""
    blocks: list[str] = []
    for turn in turns:
        if turn["role"] == "patient":
            blocks.append(
                f'<div class="bubble user"><div class="role">Patient</div>'
                f'<div class="body">{html.escape(turn["text"])}</div></div>'
            )
            continue
        extra = ""
        has_graph_here = bool(arm == 3 and turn.get("graph_json"))
        steps = turn.get("reasoning_steps") or []
        if steps:
            extra += _render_reasoning_cards_html(steps)
        elif turn.get("reasoning"):
            extra += (
                '<div class="reasoning"><strong>Clinical reasoning</strong>'
                f'<pre>{html.escape(turn["reasoning"])}</pre></div>'
            )
        if has_graph_here:
            payload = json.dumps(
                json.loads(turn["graph_json"]), ensure_ascii=False
            ).replace("<", "\\u003c")
            extra += (
                '<div class="graph">'
                f'<div class="traversal-debug" data-traversal="{html.escape(payload, quote=True)}"></div></div>'
            )
        bot_cls = "bubble bot has-graph" if has_graph_here else "bubble bot"
        blocks.append(
            f'<div class="{bot_cls}"><div class="role">Chatbot</div>'
            f'<div class="body">{html.escape(turn["text"])}</div>{extra}</div>'
        )
    head_extra = ""
    scripts = ""
    if arm == 3:
        head_extra = '\n<link rel="stylesheet" href="tri_back_cytoscape.css" />'
        scripts = """
<script src="cytoscape-3.30.4.min.js"></script>
<script src="tri_back_cytoscape.js"></script>
<script src="graph_inline.js"></script>
"""
    main_max_width = "1080px" if arm == 3 else "760px"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>{head_extra}
<style>
body {{ font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background:#f3f0ea; color:#1c1b19; margin:0; line-height:1.45; }}
main {{ max-width: {main_max_width}; margin: 0 auto; padding: 28px 18px 64px; }}
.bubble {{ border-radius: 14px; padding: 12px 14px; margin: 10px 0; }}
.bubble > .body {{ white-space: pre-wrap; word-break: break-word; }}
.user {{ background:#fff6e8; margin-left: 18%; }}
.bot {{ background:#e4ebf5; margin-right: 12%; }}
.bot.has-graph {{ margin-right: 0; max-width: 100%; }}
.role {{ font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color:#5c574f; margin-bottom: 4px; }}
.reasoning, .graph {{ margin-top: 10px; }}
pre {{ white-space: pre-wrap; }}
.reasoning-panel {{ margin-top: 12px; padding: 12px 14px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px; }}
.reasoning-heading {{ font-weight: 700; font-size: 0.9rem; color: #1e3a8a; margin-bottom: 10px; }}
.reasoning-timeline {{ display: flex; flex-direction: column; gap: 8px; }}
.reasoning-step-card {{ display: flex; align-items: flex-start; gap: 10px; padding: 10px 12px; background: #ffffff; border: 1px solid #e2e8f0; border-left: 3px solid #2563eb; border-radius: 8px; }}
.reasoning-step-badge {{ flex: 0 0 24px; width: 24px; height: 24px; border-radius: 999px; background: #2563eb; color: #ffffff; font-size: 0.78rem; font-weight: 700; display: inline-flex; align-items: center; justify-content: center; margin-top: 1px; }}
.reasoning-step-body {{ flex: 1; min-width: 0; }}
.reasoning-step-title {{ font-weight: 700; font-size: 0.88rem; color: #1e3a8a; margin-bottom: 2px; }}
.reasoning-step-summary {{ font-size: 0.86rem; line-height: 1.44; color: #1e293b; }}
.reasoning-disclaimer {{ margin-top: 9px; font-size: 0.76rem; color: #475569; }}
</style>
</head>
<body>
<main>
<h1>{html.escape(title)}</h1>
{''.join(blocks)}
</main>
{scripts}
</body>
</html>
"""


def standalone_text(turns: list[dict[str, Any]]) -> str:
    text_lines: list[str] = []
    for turn in turns:
        who = "Patient" if turn["role"] == "patient" else "Chatbot"
        text_lines.append(f"{who}: {turn['text']}")
        if turn.get("reasoning"):
            text_lines.append(turn["reasoning"])
    return "\n\n".join(text_lines) + "\n"


def write_arm_files(
    directory: Path,
    messages: list[dict[str, Any]],
    *,
    session: dict[str, Any] | None = None,
) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for arm, name in ARM_NAMES.items():
        turns = view_turns(messages, arm, session=session)
        page = standalone_html(turns, title=f"{name}", arm=arm)
        html_path = directory / f"{name}.html"
        html_path.write_text(page, encoding="utf-8")
        (directory / f"{name}.txt").write_text(standalone_text(turns), encoding="utf-8")
        hashes[name] = hashlib.sha256(page.encode("utf-8")).hexdigest()
    _copy_arm3_assets(directory)
    return hashes


def _copy_arm3_assets(directory: Path) -> None:
    """Sit the graph scripts next to the downloaded HTML so it opens offline."""
    testing = Path(__file__).resolve().parent
    study = _STUDY / "assets"
    pairs = (
        (testing / "static" / "cytoscape-3.30.4.min.js", "cytoscape-3.30.4.min.js"),
        (study / "tri_back_cytoscape.js", "tri_back_cytoscape.js"),
        (study / "tri_back_cytoscape.css", "tri_back_cytoscape.css"),
        (study / "graph_inline.js", "graph_inline.js"),
    )
    for source, name in pairs:
        if source.is_file():
            shutil.copyfile(source, directory / name)
