"""One-shot rephrase of an intake assistant bubble (no graph invoke)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, RemoveMessage

from app.domains import DomainPack, get_domain_pack, load_ontology_for_pack
from app.services.graphrag.ontology import RedFlagOntology
from app.services.intake_llm import (
    REPHRASE_MAX_CHARS,
    rephrase_assistant_text,
)
from app.session_store import load_session, save_session

_log = logging.getLogger(__name__)

_INTRO_MESSAGE_ID = "msg_intro"
_ASSISTANT_TURN_ID = re.compile(r"^msg_(\d+)$")


@dataclass
class RephraseOutcome:
    status: str
    response: str = ""
    questions_asked: int = 0
    question_mode: bool = True
    rephrased: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _is_rephraseable(msg: dict[str, Any], *, last_assistant: bool, orch_question: bool) -> bool:
    if msg.get("role") != "assistant":
        return False
    if str(msg.get("message_id") or "") == _INTRO_MESSAGE_ID:
        return False
    if msg.get("question_mode") is False:
        return False
    if msg.get("question_mode") is True:
        return True
    return last_assistant and orch_question


def _paired_assistant_indexes(messages: list[dict[str, Any]]) -> list[int]:
    """Assistants that follow a user turn, in order. Leading intro rows are skipped."""
    indexes: list[int] = []
    user_i = -1
    awaiting_assistant = False
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "user":
            user_i += 1
            awaiting_assistant = True
            continue
        if role != "assistant" or user_i < 0 or not awaiting_assistant:
            continue
        awaiting_assistant = False
        indexes.append(idx)
    return indexes


def _patch_checkpoint_last_assistant(graph: Any, session_id: str, old: str, new: str) -> None:
    if graph is None or not old or old == new:
        return
    config = {"configurable": {"thread_id": session_id}}
    try:
        snapshot = graph.get_state(config)
        values = snapshot.values if snapshot is not None else {}
        messages = list(values.get("messages") or [])
    except Exception as exc:  # noqa: BLE001
        _log.info("rephrase checkpoint read failed session=%s: %s", session_id, exc)
        return
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if content.strip() != old.strip():
            continue
        mid = getattr(msg, "id", None)
        if not mid:
            return
        try:
            graph.update_state(
                config,
                {"messages": [RemoveMessage(id=mid), AIMessage(content=new, id=mid)]},
            )
        except Exception as exc:  # noqa: BLE001
            _log.info("rephrase checkpoint patch failed session=%s: %s", session_id, exc)
        return


def _intake_row_for_message(stored: dict[str, Any], message_id: str) -> dict[str, Any] | None:
    """Intake-history row stamped with this bubble. Not the latest orchestrator slot."""
    found: dict[str, Any] | None = None
    for row in stored.get("intake_history") or []:
        if isinstance(row, dict) and str(row.get("message_id") or "") == message_id:
            found = row
    return found


def _topic_for_row(
    row: dict[str, Any] | None,
    *,
    pack: DomainPack | None = None,
    ontology: RedFlagOntology | None = None,
) -> str | None:
    """Build a concise topic description from the bubble's own intake_history row."""
    if not isinstance(row, dict):
        return None
    active_pack = pack if pack is not None else get_domain_pack()

    slots: list[str] = []
    for slot in row.get("slots_being_asked") or []:
        if isinstance(slot, str) and slot.strip() and slot.strip() not in slots:
            slots.append(slot.strip())

    parts: list[str] = []
    for slot in slots:
        spec = active_pack.hpi_slot_spec(slot)
        if spec is not None and spec.intake_brief:
            parts.append(spec.intake_brief)
        else:
            parts.append(slot)

    factor_names: list[str] = []
    for item in row.get("asked_factors") or []:
        if isinstance(item, str) and item.strip() and item.strip() not in factor_names:
            factor_names.append(item.strip())
    if factor_names:
        ont = ontology
        if ont is None:
            try:
                ont = load_ontology_for_pack(active_pack)
            except Exception as exc:  # noqa: BLE001
                _log.info("rephrase ontology unavailable (%s); using raw factor names", exc)
                ont = None
        for fname in factor_names:
            spec = None
            if ont is not None:
                try:
                    spec = ont.get_factor_question_spec(fname)
                except Exception:  # noqa: BLE001
                    spec = None
            if spec is not None and spec.intent.strip():
                parts.append(f"{fname} ({spec.intent.strip()})")
            else:
                parts.append(fname)

    if not parts:
        return None
    return "; ".join(parts)


def _rephrase_matches_row(text: str, row: dict[str, Any] | None = None) -> bool:
    """Pure shape check: non-empty stripped string within the character cap."""
    del row
    stripped = (text or "").strip()
    return bool(stripped) and len(stripped) <= REPHRASE_MAX_CHARS


def rephrase_session_message(
    *,
    session_id: str,
    message_id: str,
    graph: Any = None,
) -> RephraseOutcome:
    """Rewrite one assistant bubble in session JSON. Does not increment questions_asked."""
    sid = (session_id or "").strip()
    mid = (message_id or "").strip()
    if not sid or not mid:
        return RephraseOutcome(status="not_found")

    stored = load_session(sid)
    if not stored:
        return RephraseOutcome(status="not_found")

    messages = [dict(m) for m in (stored.get("messages") or []) if isinstance(m, dict)]
    orch = stored.get("orchestrator") if isinstance(stored.get("orchestrator"), dict) else {}
    questions_asked = int(orch.get("questions_asked") or 0)
    orch_question = bool(orch.get("question_mode"))

    last_assistant_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            last_assistant_idx = i
            break

    target_idx = None
    for i, msg in enumerate(messages):
        if str(msg.get("message_id") or "") == mid:
            target_idx = i
            break
    if target_idx is None:
        match = _ASSISTANT_TURN_ID.fullmatch(mid)
        if match:
            paired = _paired_assistant_indexes(messages)
            nth = int(match.group(1))
            if 0 <= nth < len(paired):
                cand_idx = paired[nth]
                if not str(messages[cand_idx].get("message_id") or "").strip():
                    target_idx = cand_idx
    if target_idx is None:
        return RephraseOutcome(status="not_found", questions_asked=questions_asked)

    target = messages[target_idx]
    if target.get("rephrased"):
        return RephraseOutcome(
            status="already",
            response=str(target.get("content") or ""),
            questions_asked=questions_asked,
            question_mode=bool(target.get("question_mode", True)),
        )
    last_assistant = target_idx == last_assistant_idx
    if not _is_rephraseable(target, last_assistant=last_assistant, orch_question=orch_question):
        return RephraseOutcome(
            status="not_question",
            response=str(target.get("content") or ""),
            questions_asked=questions_asked,
            question_mode=False,
        )

    original = str(target.get("content") or "").strip()
    if not original:
        return RephraseOutcome(status="not_found", questions_asked=questions_asked)

    pack = get_domain_pack(stored.get("triage_profile_id"))
    target_row = _intake_row_for_message(stored, str(target.get("message_id") or mid))
    topic = _topic_for_row(target_row, pack=pack)
    rewritten = rephrase_assistant_text(
        original,
        topic=topic,
        domain_label=pack.domain_label,
        system_instruction=pack.load_system_instruction(),
    )
    if rewritten is None:
        return RephraseOutcome(
            status="unavailable",
            response=original,
            questions_asked=questions_asked,
        )
    if (rewritten or "").strip() == original or not _rephrase_matches_row(rewritten, target_row):
        return RephraseOutcome(
            status="rejected",
            response=original,
            questions_asked=questions_asked,
            question_mode=True,
            rephrased=False,
        )

    messages[target_idx]["content"] = rewritten
    messages[target_idx]["rephrased"] = True
    save_session(sid, messages=messages)
    if last_assistant:
        _patch_checkpoint_last_assistant(graph, sid, original, rewritten)
    return RephraseOutcome(
        status="ok",
        response=rewritten,
        questions_asked=questions_asked,
        question_mode=True,
        rephrased=True,
    )
