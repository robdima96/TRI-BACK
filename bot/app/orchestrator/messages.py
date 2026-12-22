"""LangChain message helpers for API / audit JSON and prompt history."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def user_message_count(messages: list | None) -> int:
    """Count user turns in a LangChain or dict transcript."""
    n = 0
    for m in messages or []:
        if isinstance(m, HumanMessage):
            n += 1
        elif isinstance(m, dict) and m.get("role") == "user":
            n += 1
    return n


def transcript_from_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Flatten chat history to user/assistant dicts for session JSON."""
    out: list[dict[str, str]] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": _text_content(m.content)})
        elif isinstance(m, AIMessage):
            out.append({"role": "assistant", "content": _text_content(m.content)})
    return out


def _text_content(content: str | list[str | dict] | Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "".join(parts)
    return str(content or "")


def recent_conversation_turns(
    state: Mapping[str, Any],
    *,
    max_turns: int = 4,
    exclude_latest_user: str = "",
    include_fallback_message: bool = False,
) -> list[dict[str, str]]:
    """Return up to the last ``max_turns`` user/assistant exchanges from ``state``.

    Each item has ``{"role": "user" | "assistant", "content": str}``.
    """
    raw_msgs = state.get("messages") or ()
    turns: list[dict[str, str]] = []
    for item in raw_msgs:
        if isinstance(item, Mapping):
            role = str(item.get("role") or "").strip().casefold()
            content = _text_content(item.get("content")).strip()
        else:
            role = str(getattr(item, "type", "") or "").strip().casefold()
            content = _text_content(getattr(item, "content", "")).strip()
        if not content:
            continue
        if role in {"human", "user"}:
            turns.append({"role": "user", "content": content})
        elif role in {"ai", "assistant"}:
            turns.append({"role": "assistant", "content": content})

    if (
        exclude_latest_user
        and turns
        and turns[-1]["role"] == "user"
        and turns[-1]["content"].strip().casefold()
        == exclude_latest_user.strip().casefold()
    ):
        turns.pop()

    if not turns and include_fallback_message:
        latest = str(
            state.get("message_normalized") or state.get("message") or ""
        ).strip()
        if latest:
            turns.append({"role": "user", "content": latest})

    limit = max(1, int(max_turns)) * 2
    return turns[-limit:]
