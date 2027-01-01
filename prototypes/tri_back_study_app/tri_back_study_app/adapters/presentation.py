"""Presentation adapters keyed by effective group_id."""

from __future__ import annotations

import re

import tri_back_study_app.config as study_config
from tri_back_study_app.adapters.base import ChatTurnResult
from tri_back_study_app.adapters.http_client import call_chat_api, call_rephrase_api
from tri_back_study_app.graph import (
    arm3_graph_json,
    build_reasoning_steps,
    parse_traversal_payload,
    reasoning_text,
)
from tri_back_study_app.models.chat_types import filter_display_citations

_SENTENCE_SPLIT = re.compile(r"(?<!\d)(?<=[.!?])\s+")
_NUMBERED_ITEM = re.compile(r"^\s*\d+\.\s")
_INSTRUCTION_HEADING = re.compile(
    r"accuracy|graph disposition brief|no diagnosis/prescription|"
    r"step-by-step derivation|strictly follow",
    re.I,
)
_TRIAGE_SPEECH = re.compile(
    r"\b("
    r"emergency department|emergency room|\bed\b|urgent care|self-care|"
    r"see a (?:doctor|clinician|physician)|go to (?:the )?(?:er|hospital)|"
    r"in-person assessment"
    r")\b",
    re.I,
)


def simplify_disposition(text: str, *, max_sentences: int = 2) -> str:
    """Arm 1: keep the triage recommendation, drop elongated explanation.

    Numbered-list periods (``2. ``) are not sentence boundaries. Instruction
    headings and tiny fragments are skipped so a leaked CoT cannot collapse to
    `` `. 2. ``. If nothing usable remains, keep the original text.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(cleaned) if p.strip()]
    usable: list[str] = []
    for part in parts:
        if _NUMBERED_ITEM.match(part):
            continue
        if len(part) <= 3 and not _TRIAGE_SPEECH.search(part):
            continue
        if _INSTRUCTION_HEADING.search(part) and not _TRIAGE_SPEECH.search(part):
            continue
        usable.append(part)
    if not usable:
        return cleaned
    chosen = usable[:max_sentences]
    return " ".join(chosen)


def apply_arm_presentation(
    result: ChatTurnResult,
    group_id: int,
    *,
    graph_default_style: str | None = None,
    graph_allow_switch: bool | None = None,
) -> ChatTurnResult:
    """Arm 1, 2, or 3 presentation. Mutates and returns ``result``.

    Arm 1 shortens a disposition to two sentences and hides reasoning and the
    graph. Arm 2 populates up to 15 structured plain-English reasoning steps plus a
    plain-text serialization. Arm 3 adds the traversal graph payload on
    non-question turns. Any other group id hides both extras.
    """
    result.citations = filter_display_citations(result.citations)
    trace = parse_traversal_payload(result.graph_traversal)
    effective_style = (
        graph_default_style
        if graph_default_style is not None
        else study_config.GRAPH_DEFAULT_STYLE
    )
    effective_allow_switch = (
        bool(graph_allow_switch)
        if graph_allow_switch is not None
        else (not study_config.GRAPH_STYLE_LOCK)
    )

    if group_id == 1:
        if result.disposition_turn and not result.closing_prompt:
            result.response = simplify_disposition(result.response)
        result.reasoning_steps = []
        result.reasoning_text = None
        result.graph_json = None
        result.has_graph = False
    elif group_id == 2:
        if result.question_mode or result.closing_prompt:
            result.reasoning_steps = []
            result.reasoning_text = None
        else:
            steps = build_reasoning_steps(
                trace,
                llm_steps=result.reasoning_steps,
            )
            result.reasoning_steps = steps
            result.reasoning_text = (
                reasoning_text(trace, llm_steps=steps) or None if steps else None
            )
        result.graph_json = None
        result.has_graph = False
    elif group_id == 3:
        result.reasoning_steps = []
        result.reasoning_text = None
        if result.question_mode or result.closing_prompt:
            result.graph_json = None
            result.has_graph = False
        else:
            payload = arm3_graph_json(
                trace,
                default_style=effective_style,
                allow_style_switch=effective_allow_switch,
            )
            result.graph_json = payload
            result.has_graph = bool(payload)
    else:
        result.reasoning_steps = []
        result.reasoning_text = None
        result.graph_json = None
        result.has_graph = False
    return result


class PresentationAdapter:
    def __init__(
        self,
        group_id: int,
        *,
        graph_default_style: str | None = None,
        graph_allow_switch: bool | None = None,
    ) -> None:
        self.group_id = group_id
        self.graph_default_style = graph_default_style
        self.graph_allow_switch = graph_allow_switch

    async def send_message(self, session_id: str, message: str) -> ChatTurnResult:
        result = await call_chat_api(session_id, message)
        return apply_arm_presentation(
            result,
            self.group_id,
            graph_default_style=self.graph_default_style,
            graph_allow_switch=self.graph_allow_switch,
        )

    async def rephrase_message(self, session_id: str, message_id: str) -> ChatTurnResult:
        return await call_rephrase_api(session_id, message_id)


def get_presentation_adapter(group_id: int) -> PresentationAdapter:
    arm = group_id if group_id in (1, 2, 3) else 1
    return PresentationAdapter(arm)
