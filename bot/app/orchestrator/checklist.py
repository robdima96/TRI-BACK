"""Clinical checklist merge, row serialization, formatting, and stable identity helpers."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from app.schemas import ChecklistItem, ChecklistItemDump


def new_checklist_id() -> str:
    """Opaque stable id for a checklist row (not position-based)."""
    return f"cl_{uuid.uuid4().hex[:12]}"


def _coerce_confirmed(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes"}
    return bool(value)


def ensure_row_identity(row: dict[str, Any]) -> dict[str, Any]:
    """Copy a checklist row, assigning ``id`` and normalizing ``confirmed`` if needed."""
    out = dict(row)
    raw_id = str(out.get("id") or "").strip()
    if not raw_id:
        out["id"] = new_checklist_id()
    else:
        out["id"] = raw_id
    if "confirmed" in out:
        out["confirmed"] = _coerce_confirmed(out.get("confirmed"))
    else:
        out["confirmed"] = False
    return out


def ensure_checklist_ids(checklist: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every row has a stable ``id`` and a boolean ``confirmed`` flag."""
    return [ensure_row_identity(row) for row in checklist]


def checklist_row_key(row: Mapping[str, Any] | ChecklistItem) -> tuple[str, str, str, str]:
    """Dedupe key ``(text, kind, source, label)`` ignoring id/confirmed."""
    if isinstance(row, ChecklistItem):
        return (row.text, row.kind, row.source, row.label)
    return (
        str(row.get("text", "")),
        str(row.get("kind", "")),
        str(row.get("source", "")),
        str(row.get("label", "")),
    )


content_dedupe_key = checklist_row_key


def dump_checklist_rows(
    items: Sequence[ChecklistItem | Mapping[str, Any]] | None,
) -> list[ChecklistItemDump]:
    """Normalize a sequence of ``ChecklistItem`` or dict rows into plain dicts."""
    rows: list[ChecklistItemDump] = []
    for item in items or ():
        if isinstance(item, ChecklistItem):
            rows.append(item.model_dump(exclude_none=True))
        elif isinstance(item, Mapping):
            rows.append(dict(item))
    return rows


def format_checklist_summary(
    clinical_checklist: Sequence[Mapping[str, Any] | ChecklistItem] | None,
    *,
    max_items: int | None = None,
    empty_text: str = "  (none recorded yet)",
    default_tag: str = "fact",
) -> str:
    """Render checklist rows as compact ``- [tag] text`` lines for LLM prompts."""
    rows = dump_checklist_rows(clinical_checklist)
    if max_items is not None:
        rows = rows[:max_items]
    lines: list[str] = []
    for row in rows:
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        kind = str(row.get("kind") or "").strip()
        label = str(row.get("label") or "").strip()
        tag = f"{kind}/{label}" if label and label != kind else (kind or default_tag)
        lines.append(f"  - [{tag}] {text}")
    return "\n".join(lines) if lines else empty_text


def merge_checklist_items(
    prior: list[dict[str, Any]],
    current_items: list[ChecklistItem],
) -> list[dict[str, Any]]:
    """Dedupe by (text, kind, source, label); append new items; preserve prior ids."""
    out: list[dict[str, Any]] = ensure_checklist_ids([dict(x) for x in prior])
    seen = {checklist_row_key(i) for i in out}
    for it in current_items:
        d = it.model_dump(exclude_none=True)
        key = checklist_row_key(d)
        if key in seen:
            continue
        if not str(d.get("id") or "").strip():
            d["id"] = new_checklist_id()
        d["confirmed"] = _coerce_confirmed(d.get("confirmed", False))
        seen.add(key)
        out.append(d)
    return out
