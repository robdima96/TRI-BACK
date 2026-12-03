"""Shared JSON parsing helpers for bounded structured model replies."""

from __future__ import annotations

import json
import re
from typing import Any

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _first_json_object(text: str) -> dict[str, Any] | None:
    """Tolerantly extract the first JSON object from model output."""
    if not text:
        return None
    fence = _JSON_FENCE_RE.search(text)
    candidates: list[str] = []
    if fence:
        candidates.append(fence.group(1))
    # Brace-matched fallback scan.
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    candidates.append(text[start : i + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None
