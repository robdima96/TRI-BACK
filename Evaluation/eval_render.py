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

ARM_NAMES = {1: "arm1_low", 2: "arm2_med", 3: "arm3_high"}
ARM_LABELS = {1: "Low", 2: "Medium", 3: "High"}


def present_message(raw: dict[str, Any], arm: int) -> dict[str, Any]:
    turn = chat_turn_from_payload(raw or {})
    apply_arm_presentation(turn, arm)
    return {
        "text": turn.response,
        "reasoning": turn.reasoning_text or "",
        "graph_json": turn.graph_json or "",
        "has_graph": bool(turn.has_graph),
        "kind": _kind(raw or {}),
    }


def _kind(raw: dict[str, Any]) -> str:
    if raw.get("escalated"):
        return "escalation"
    if raw.get("closing_prompt"):
        return "closing_prompt"
    if raw.get("disposition_turn"):
        return "disposition"
    if raw.get("question_mode"):
        return "question"
    return "other"


def view_turns(messages: list[dict[str, Any]], arm: int, *, trim: str = "full", trim_n: int = 4) -> list[dict[str, Any]]:
    view: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "patient":
            view.append({"role": "patient", "text": str(message.get("text") or ""), "kind": "patient"})
            continue
        presented = present_message(message.get("raw") or {"response": message.get("text") or ""}, arm)
        presented["role"] = "chatbot"
        view.append(presented)
    return _trim(view, trim, trim_n)


def _trim(view: list[dict[str, Any]], trim: str, trim_n: int) -> list[dict[str, Any]]:
    if trim == "from_closing_prompt":
        for index, turn in enumerate(view):
            if turn.get("kind") == "closing_prompt":
                return view[index:]
        return view
    if trim == "last_n_exchanges":
        keep = max(1, trim_n) * 2
        return view[-keep:]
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
        "pass": patient_ok and question_ok and band_ok and reasoning_only_advice and graph_only_non_question,
    }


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
        if turn.get("reasoning"):
            extra += (
                '<div class="reasoning"><strong>Clinical reasoning</strong>'
                f'<pre>{html.escape(turn["reasoning"])}</pre></div>'
            )
        if arm == 3 and turn.get("graph_json"):
            payload = json.dumps(json.loads(turn["graph_json"]), ensure_ascii=False).replace("<", "\\u003c")
            extra += (
                '<div class="graph"><strong>Graph traversal (debug)</strong>'
                f'<div class="traversal-debug" data-traversal="{html.escape(payload, quote=True)}"></div></div>'
            )
        blocks.append(
            f'<div class="bubble bot"><div class="role">Chatbot</div>'
            f'<div class="body">{html.escape(turn["text"])}</div>{extra}</div>'
        )
    scripts = ""
    if arm == 3:
        scripts = """
<script src="cytoscape-3.30.4.min.js"></script>
<script src="tri_back_cytoscape.js"></script>
<script src="graph_inline.js"></script>
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
body {{ font-family: "Segoe UI", sans-serif; background:#f3f0ea; color:#1c1b19; margin:0; }}
main {{ max-width: 760px; margin: 0 auto; padding: 28px 18px 64px; }}
.bubble {{ border-radius: 14px; padding: 12px 14px; margin: 10px 0; white-space: pre-wrap; }}
.user {{ background:#fff6e8; margin-left: 18%; }}
.bot {{ background:#e4ebf5; margin-right: 12%; }}
.role {{ font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color:#5c574f; }}
.reasoning, .graph {{ margin-top: 10px; }}
.traversal-debug {{ min-height: 420px; }}
pre {{ white-space: pre-wrap; }}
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


def write_arm_files(directory: Path, messages: list[dict[str, Any]], *, trim: str, trim_n: int) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for arm, name in ARM_NAMES.items():
        turns = view_turns(messages, arm, trim=trim, trim_n=trim_n)
        page = standalone_html(turns, title=f"{name}", arm=arm)
        html_path = directory / f"{name}.html"
        html_path.write_text(page, encoding="utf-8")
        text_lines = []
        for turn in turns:
            who = "Patient" if turn["role"] == "patient" else "Chatbot"
            text_lines.append(f"{who}: {turn['text']}")
            if turn.get("reasoning"):
                text_lines.append(turn["reasoning"])
        (directory / f"{name}.txt").write_text("\n\n".join(text_lines) + "\n", encoding="utf-8")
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
        (study / "graph_inline.js", "graph_inline.js"),
    )
    for source, name in pairs:
        if source.is_file():
            shutil.copyfile(source, directory / name)
