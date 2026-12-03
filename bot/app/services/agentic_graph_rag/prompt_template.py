"""Load and render the editable clinical reasoning framework.

The clinical prose lives in ``prompts/clinical_reasoning_framework.md`` (edit that
file to change the reasoning). This module fills the ``{placeholders}`` and appends
the machine-readable action protocol so the framework file can stay purely
clinical.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from app.schemas import Evidence
from app.services.agentic_graph_rag.ontology import RedFlagOntology, render_ontology_card
from app.services.agentic_graph_rag.tools import render_tool_catalog

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
FRAMEWORK_PATH = _PROMPTS_DIR / "clinical_reasoning_framework.md"
TRADITIONAL_RAG_FRAMEWORK_PATH = (
    _PROMPTS_DIR / "traditional_rag_reasoning_framework.md"
)
INTAKE_FRAMEWORK_PATH = _PROMPTS_DIR / "intake_grounding_framework.md"

_HTML_COMMENT = ("<!--", "-->")

# Appended after the editable framework so the .md file stays clinical-only.
_ACTION_PROTOCOL = """

# Response protocol (machine-read — do not deviate)

Respond with exactly ONE JSON object per turn and nothing else.

To call a tool:
{{"thought": "<brief reasoning>", "action": "<tool_name>", "action_input": {{<args>}}}}

To finish with the patient-facing triage response:
{{"thought": "<brief reasoning>", "final_answer": "<triage response text>", "concluded_condition": "<one exact condition name from the ontology card>"}}

Rules:
- Output raw JSON only (no markdown fences, no prose outside the JSON).
- Call one tool at a time; wait for its OBSERVATION before the next step.
- After at most {max_steps} tool calls you MUST return a final_answer.
- action_input must be a JSON object (use {{}} when the tool takes no arguments).
- concluded_condition is required with final_answer. It is the one condition this disposition concludes. It is not a condition you merely opened or saw in the touched-condition list.
- The patient reply's triage level must be the level for that concluded condition.
"""


def _strip_leading_comment(text: str) -> str:
    """Remove the leading HTML editor-guidance comment block, if present."""
    stripped = text.lstrip()
    start, end = _HTML_COMMENT
    if stripped.startswith(start):
        idx = stripped.find(end)
        if idx != -1:
            return stripped[idx + len(end):].lstrip()
    return text


@lru_cache(maxsize=4)
def _load_framework_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    return _strip_leading_comment(raw)


def _evidence_block(evidence: list[Evidence]) -> str:
    if not evidence:
        return "No evidence gathered yet. Use the tools to retrieve it."
    lines = [f'- [{e.source}] "{e.snippet[:280]}"' for e in evidence[:20]]
    return "\n".join(lines)


def render_system_prompt(
    *,
    ontology: RedFlagOntology,
    matched_factors: list[str],
    touched_conditions: list[dict[str, object]],
    intake_summary: str | None,
    evidence: list[Evidence],
    max_steps: int,
    graph_enabled: bool,
) -> str:
    """Fill the editable framework and append the action protocol."""
    framework_path = FRAMEWORK_PATH if graph_enabled else TRADITIONAL_RAG_FRAMEWORK_PATH
    framework = _load_framework_text(framework_path)
    touched = (
        "\n".join(
            "- "
            + str(row["condition"])
            + ": "
            + str(row["factor_hit_count"])
            + " factor hit(s) ["
            + ", ".join(str(v) for v in row.get("matched_factors", []))
            + "]"
            for row in touched_conditions
        )
        if touched_conditions
        else "(none)"
    )
    filled = framework.format(
        ontology_card=render_ontology_card(ontology),
        tool_catalog=render_tool_catalog(),
        matched_factors=", ".join(matched_factors) if matched_factors else "(none matched)",
        touched_conditions=touched,
        intake_summary=(intake_summary or "(no structured intake available)").strip(),
        evidence_block=_evidence_block(evidence),
    )
    return filled + _ACTION_PROTOCOL.format(max_steps=max_steps)


_INTAKE_PROTOCOL = """

# Response protocol (machine-read — do not deviate)

Respond with exactly ONE JSON object per turn and nothing else.

To call a tool:
{{"thought": "<brief reasoning>", "action": "<tool_name>", "action_input": {{<args>}}}}

To finish with the message the patient will read:
{{"thought": "<brief reasoning>", "final_answer": "<patient message>"}}

Rules:
- Output raw JSON only (no markdown fences, no prose outside the JSON).
- Call one tool at a time. You have at most {max_steps} turns, including the final_answer.
- final_answer must ask the planned topic. Do not change that topic.
- Do not recommend care. Do not set question_mode. There is no other action.
"""


def render_intake_system_prompt(
    *,
    planned_topic: str,
    checklist_notes: str | None,
    max_steps: int,
) -> str:
    """Intake question prompt. Does not load the disposition framework."""
    from app.services.agentic_graph_rag.tools import INTAKE_TOOL_NAMES, render_tool_catalog

    framework = _load_framework_text(INTAKE_FRAMEWORK_PATH)
    notes = (checklist_notes or "").strip() or "(none)"
    filled = (
        framework.replace("{tool_catalog}", render_tool_catalog(INTAKE_TOOL_NAMES))
        .replace("{planned_topic}", (planned_topic or "").strip())
        .replace("{checklist_notes}", notes)
    )
    return filled + _INTAKE_PROTOCOL.format(max_steps=max_steps)
