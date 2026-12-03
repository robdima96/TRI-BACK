"""Second-pass KG factor grounding for checklist rows stage 1 left unmatched.

Runs only when :func:`select_unmatched_groundable_deltas` finds groundable
checklist delta rows and the generator is configured. Python guardrails drop
anything the model is not allowed to affirm. Accepted names are written to
``ChecklistItem.kg_factors`` and :func:`match_turn_to_factors` is re-run so
``llm_kg`` hits, deny/skip, and polarity stay inside the deterministic matcher.

This module does not call :func:`apply_factor_states`. The enricher node owns
session factor state.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.schemas import ChecklistItem
from app.services.generator import generate_from_messages, generator_model_configured
from app.services.graphrag.csv_rows import load_factor_sheet
from app.services.graphrag.neo4j_config import (
    DEFAULT_FACTORS_PATH,
    DEFAULT_INVENTORY_PATH,
)
from app.services.graphrag.schemas import FactorMatch
from app.services.rag.factor_matcher import (
    _decision_for_hit,
    _gap_for_match,
    _row_id,
    checklist_row_deltas,
    match_turn_to_factors,
)
from app.services.rag.factor_patterns import (
    THRESHOLD_GATED_FACTORS,
    _norm,
    load_factor_names,
)
from app.services.rag.factor_polarity import (
    FACTOR_STATE_DENIED,
    map_span_into_message,
    polarity_for_span,
)

_log = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)

_MAX_FACTORS_PER_ROW = 2
_MAX_CARD_SYNONYMS = 4

_DROP_GAP_CODES = frozenset(
    {
        "empty_text",
        "severity_below_threshold",
        "age_below_threshold",
        "sex_unresolved",
    }
)
_DROP_KINDS = frozenset({"demographic", "duration", "other"})
_SKIP_SOURCES = frozenset({"user_message", "enricher_span"})
_GENERIC_TEXTS = frozenset(
    {
        "n/a",
        "na",
        "none",
        "unknown",
        "back pain",
        "low back pain",
        "lower back pain",
        "lumbar pain",
        "backache",
        "sore back",
        "my back hurts",
    }
)
_PROVOCATIVE_ILLEGAL = frozenset(
    {
        "Pain relieved by rest",
        "Position change relief",
        "Improves with conservative care",
    }
)
_PALLIATIVE_ILLEGAL = frozenset(
    {
        "Movement-related pain",
        "Prolonged sitting aggravates",
        "Pain weight-bearing",
        "Constant pain",
        "Refractory pain",
    }
)

FACTOR_GROUNDING_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "matches": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "checklist_id": {"type": "STRING"},
                    "factors": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                    "reason": {"type": "STRING"},
                },
                "required": ["checklist_id", "factors", "reason"],
            },
        },
    },
    "required": ["matches"],
}


@dataclass(frozen=True)
class FactorGroundingResult:
    """Grounder outcome. ``log`` is JSON-safe for extraction_history."""

    llm_ran: bool
    checklist: list[Any]
    matches: list[FactorMatch]
    log: dict[str, Any]


def _item_dict(match: FactorMatch) -> dict[str, Any]:
    raw = match.checklist_item or {}
    return raw if isinstance(raw, dict) else {}


def _row_signature(row: Any) -> tuple[str, str, str, str]:
    if isinstance(row, dict):
        return (
            str(row.get("text") or "").strip(),
            str(row.get("kind") or "").strip(),
            str(row.get("label") or "").strip(),
            str(row.get("source") or "").strip(),
        )
    return (
        str(getattr(row, "text", "") or "").strip(),
        str(getattr(row, "kind", "") or "").strip(),
        str(getattr(row, "label", "") or "").strip(),
        str(getattr(row, "source", "") or "").strip(),
    )


def select_unmatched_groundable_deltas(
    turn_matches: list[FactorMatch],
    prior_checklist: list[Any] | None,
    current_checklist: list[Any] | None,
) -> list[FactorMatch]:
    """Checklist delta rows stage 1 left with no factor and no mentions.

    The whole-utterance ``kind="other"`` / ``source="user_message"`` match and
    enricher deny-span synthetic rows are not candidates.
    """
    deltas = checklist_row_deltas(prior_checklist, current_checklist)
    delta_ids = {rid for row in deltas if (rid := _row_id(row))}
    idless = [_row_signature(row) for row in deltas if not _row_id(row)]
    selected: list[FactorMatch] = []
    seen: set[str] = set()
    for match in turn_matches:
        item = _item_dict(match)
        source = str(item.get("source") or "").strip()
        kind = str(item.get("kind") or "").strip()
        if source in _SKIP_SOURCES or kind == "other":
            continue
        rid = str(item.get("id") or "").strip()
        if rid:
            if rid not in delta_ids or rid in seen:
                continue
        else:
            key = _row_signature(item)
            if key not in idless:
                continue
        if match.factor_name is not None or match.mentions:
            continue
        gap = _gap_for_match(match)
        if (gap or {}).get("code") in _DROP_GAP_CODES:
            continue
        if kind in _DROP_KINDS:
            continue
        if _norm(str(item.get("text") or "")) in _GENERIC_TEXTS:
            continue
        if rid:
            seen.add(rid)
        selected.append(match)
    return selected


@lru_cache(maxsize=4)
def build_kg_factor_card(
    factors_path: str = str(DEFAULT_FACTORS_PATH),
    inventory_path: str = str(DEFAULT_INVENTORY_PATH),
) -> str:
    """One stable catalog line per groundable Factor.

    Cache keys are path strings. Threshold-gated factors and rows with an
    empty intent (including Mechanical loading) are omitted.
    """
    names = set(load_factor_names(inventory_path))
    lines: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in load_factor_sheet(Path(factors_path)):
        factor = row.source_nodes.strip()
        if (
            not factor
            or factor in seen
            or factor not in names
            or factor in THRESHOLD_GATED_FACTORS
        ):
            continue
        intent = " ".join(row.intent.split())
        if not intent:
            continue
        seen.add(factor)
        synonyms = [syn.strip() for syn in row.synonyms if syn and syn.strip()]
        example = ""
        if synonyms:
            joined = "; ".join(synonyms[:_MAX_CARD_SYNONYMS])
            example = f" [e.g., {joined}]"
        lines.append((factor, f"{factor}: {intent}{example}"))
    lines.sort(key=lambda item: item[0])
    return "\n".join(line for _, line in lines)


def _candidate_payload(candidates: list[FactorMatch]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for match in candidates:
        item = _item_dict(match)
        rows.append(
            {
                "id": str(item.get("id") or "").strip(),
                "kind": str(item.get("kind") or "").strip(),
                "label": str(item.get("label") or "").strip(),
                "text": str(item.get("text") or "").strip(),
            }
        )
    return rows


def _grounding_messages(card: str, candidates: list[FactorMatch]) -> list[dict[str, str]]:
    rows = json.dumps(_candidate_payload(candidates), ensure_ascii=False)
    instruction = (
        "Map each checklist item to 0, 1, or at most 2 exact Factor names from the "
        "catalog when the finding clinically entails that Factor, or is a specific "
        "subtype or treatment of that Factor.\n"
        "Examples: pulmonary tuberculosis or osteomyelitis -> Previous infection; "
        "Crohn's disease -> Nutrient Deficiency; prednisone -> Corticosteroids; "
        "methotrexate or HIV -> Immunosuppression; lower extremity weakness -> "
        "Bilat neuro motor deficit and Neuro motor deficit; Movement makes it worse "
        "with kind provocative -> Movement-related pain; Lying down on a flat "
        "surface with kind palliative -> Pain relieved by rest.\n"
        "Do not guess unstated comorbidities. Do not map an ordinary viral cold to "
        "Previous infection. Do not map provocative items to relief factors or "
        "palliative items to aggravating factors. Return factors: [] when nothing "
        "applies.\n"
        "Use only Factor names copied from the catalog. checklist_id must be one of "
        "the ids below. Return JSON "
        '{"matches": [{"checklist_id": "<id>", "factors": ["<Factor>", ...], '
        '"reason": "<short>"}]}.\n\n'
        "Factor catalog:\n"
        f"{card}\n\n"
        "Checklist items (id, kind, label, text only):\n"
        f"{rows}"
    )
    return [{"role": "user", "content": instruction}]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _noop(
    checklist: list[Any],
    turn_matches: list[FactorMatch],
    *,
    reason: str,
    candidate_ids: list[str] | None = None,
) -> FactorGroundingResult:
    log: dict[str, Any] = {"llm_ran": False, "reason": reason, "accepted": [], "dropped": []}
    if candidate_ids is not None:
        log["candidate_ids"] = candidate_ids
    return FactorGroundingResult(
        llm_ran=False,
        checklist=checklist,
        matches=turn_matches,
        log=log,
    )


def _row_id_of(row: Any) -> str:
    if isinstance(row, dict):
        return str(row.get("id") or "").strip()
    return str(getattr(row, "id", "") or "").strip()


def _row_field(row: Any, name: str) -> Any:
    if isinstance(row, dict):
        return row.get(name)
    return getattr(row, name, None)


def _as_text(value: Any) -> str:
    return str(value or "").strip()


def _offset_pair(row: Any) -> tuple[int, int] | None:
    start = _row_field(row, "start")
    end = _row_field(row, "end")
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and not isinstance(start, bool)
        and not isinstance(end, bool)
    ):
        return start, end
    return None


def _blocking_decision(
    row: Any,
    source_message: str | None,
    span_decisions: list[dict[str, Any]] | None,
) -> str | None:
    """deny or skip when enricher span decisions cover this row."""
    text = _as_text(_row_field(row, "text"))
    found: list[str | None] = []
    offsets = _offset_pair(row)
    if offsets is not None and source_message and 0 <= offsets[0] <= offsets[1] <= len(source_message):
        found.append(
            _decision_for_hit(
                source_message,
                offsets[0],
                offsets[1],
                source_message,
                span_decisions,
            )
        )
    found.append(_decision_for_hit(text, 0, len(text), source_message, span_decisions))
    if "deny" in found:
        return "deny"
    if "skip" in found:
        if (
            _as_text(_row_field(row, "source")) == "enricher"
            and bool(_row_field(row, "confirmed"))
        ):
            return None
        return "skip"
    return None


def _item_text_denied(text: str, source_message: str | None) -> bool:
    if not text or not source_message:
        return False
    ctx, start, end = map_span_into_message(text, 0, len(text), source_message)
    if ctx != source_message:
        return False
    return polarity_for_span(ctx, start, end) == FACTOR_STATE_DENIED


def _user_message_denied_factors(turn_matches: list[FactorMatch]) -> set[str]:
    denied: set[str] = set()
    for match in turn_matches:
        item = _item_dict(match)
        if str(item.get("source") or "") != "user_message":
            continue
        if match.factor_name and match.polarity == FACTOR_STATE_DENIED:
            denied.add(match.factor_name)
        for mention in match.mentions:
            if mention.factor_name and mention.polarity == FACTOR_STATE_DENIED:
                denied.add(mention.factor_name)
    return denied


def _groundable_names() -> frozenset[str]:
    return frozenset(
        name
        for name in load_factor_names(str(DEFAULT_INVENTORY_PATH))
        if name not in THRESHOLD_GATED_FACTORS
    )


def _parse_factor_list(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    names: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def _drop(
    dropped: list[dict[str, str]],
    checklist_id: str,
    reason: str,
    factor: str | None = None,
) -> None:
    entry = {"checklist_id": checklist_id, "reason": reason}
    if factor:
        entry["factor"] = factor
    dropped.append(entry)


def _accepted_factor_map(
    payload: dict[str, Any],
    *,
    candidates: list[FactorMatch],
    checklist: list[Any],
    turn_matches: list[FactorMatch],
    source_message: str | None,
    span_decisions: list[dict[str, Any]] | None,
    dropped: list[dict[str, str]],
) -> dict[str, list[str]]:
    candidate_ids = {
        str(_item_dict(match).get("id") or "").strip()
        for match in candidates
        if str(_item_dict(match).get("id") or "").strip()
    }
    rows_by_id = {_row_id_of(row): row for row in checklist if _row_id_of(row)}
    allowed = _groundable_names()
    denied_on_message = _user_message_denied_factors(turn_matches)
    mappings = payload.get("matches")
    accepted: dict[str, list[str]] = {}
    if not isinstance(mappings, list):
        return accepted
    for raw in mappings:
        if not isinstance(raw, dict):
            _drop(dropped, "", "malformed_mapping")
            continue
        checklist_id = raw.get("checklist_id")
        if not isinstance(checklist_id, str) or not checklist_id.strip():
            _drop(dropped, "", "unknown_checklist_id")
            continue
        checklist_id = checklist_id.strip()
        if checklist_id not in candidate_ids or checklist_id not in rows_by_id:
            _drop(dropped, checklist_id, "unknown_checklist_id")
            continue
        if checklist_id in accepted:
            _drop(dropped, checklist_id, "duplicate_checklist_id")
            continue
        names = _parse_factor_list(raw.get("factors"))
        if names is None:
            _drop(dropped, checklist_id, "malformed_factors")
            continue
        if not names:
            continue
        row = rows_by_id[checklist_id]
        decision = _blocking_decision(row, source_message, span_decisions)
        if decision in {"deny", "skip"}:
            _drop(dropped, checklist_id, f"span_{decision}")
            continue
        text = _as_text(_row_field(row, "text"))
        if _item_text_denied(text, source_message):
            _drop(dropped, checklist_id, "denied_polarity")
            continue
        kind = _as_text(_row_field(row, "kind"))
        illegal = (
            _PROVOCATIVE_ILLEGAL
            if kind == "provocative"
            else _PALLIATIVE_ILLEGAL
            if kind == "palliative"
            else frozenset()
        )
        kept: list[str] = []
        for name in names:
            if name in THRESHOLD_GATED_FACTORS or name not in allowed:
                reason = (
                    "threshold_gated"
                    if name in THRESHOLD_GATED_FACTORS
                    else "unknown_factor"
                )
                _drop(dropped, checklist_id, reason, name)
                continue
            if name in illegal:
                _drop(dropped, checklist_id, "kind_conflict", name)
                continue
            kept.append(name)
        if any(name in denied_on_message for name in kept):
            _drop(dropped, checklist_id, "denied_on_user_message")
            continue
        if len(kept) > _MAX_FACTORS_PER_ROW:
            for extra in kept[_MAX_FACTORS_PER_ROW:]:
                _drop(dropped, checklist_id, "over_cap", extra)
            kept = kept[:_MAX_FACTORS_PER_ROW]
        if kept:
            accepted[checklist_id] = kept
    return accepted


def _stamp_checklist(checklist: list[Any], accepted: dict[str, list[str]]) -> list[Any]:
    stamped: list[Any] = []
    for row in checklist:
        rid = _row_id_of(row)
        factors = accepted.get(rid)
        if not factors:
            stamped.append(dict(row) if isinstance(row, dict) else row)
            continue
        joined = "; ".join(factors)
        if isinstance(row, dict):
            copied = dict(row)
            copied["kg_factors"] = joined
            stamped.append(copied)
        elif isinstance(row, ChecklistItem):
            stamped.append(row.model_copy(update={"kg_factors": joined}))
        else:
            stamped.append(row)
    return stamped


def ground_unmatched_deltas_to_kg(
    *,
    checklist: list[Any],
    prior_checklist: list[Any] | None,
    turn_matches: list[FactorMatch],
    source_message: str | None,
    span_decisions: list[dict[str, Any]] | None,
) -> FactorGroundingResult:
    """Ground unmatched checklist deltas, then re-match so llm_kg hits land.

    An empty candidate list or an unconfigured generator returns immediately
    with ``llm_ran`` false. Generator and parse failures leave the checklist
    and the stage-1 matches unchanged.
    """
    checklist = list(checklist or [])
    turn_matches = list(turn_matches or [])
    candidates = select_unmatched_groundable_deltas(
        turn_matches, prior_checklist, checklist
    )
    candidate_ids = [
        str(_item_dict(match).get("id") or "").strip() for match in candidates
    ]
    if not candidates:
        return _noop(
            checklist,
            turn_matches,
            reason="no_groundable_deltas",
            candidate_ids=[],
        )
    if not generator_model_configured():
        return _noop(
            checklist,
            turn_matches,
            reason="generator_not_configured",
            candidate_ids=candidate_ids,
        )

    try:
        card = build_kg_factor_card(
            str(DEFAULT_FACTORS_PATH),
            str(DEFAULT_INVENTORY_PATH),
        )
        messages = _grounding_messages(card, candidates)
    except Exception as exc:
        _log.exception("kg factor grounding prompt failed: %s", exc)
        return FactorGroundingResult(
            llm_ran=False,
            checklist=checklist,
            matches=turn_matches,
            log={
                "llm_ran": False,
                "reason": "prompt_build_failed",
                "error": str(exc),
                "candidate_ids": candidate_ids,
                "accepted": [],
                "dropped": [],
            },
        )

    try:
        raw = generate_from_messages(
            messages,
            max_new_tokens=512,
            temperature=0.0,
            thinking_level="MINIMAL",
            response_mime_type="application/json",
            response_schema=FACTOR_GROUNDING_RESPONSE_SCHEMA,
        )
    except Exception as exc:
        _log.exception("kg factor grounding LLM failed: %s", exc)
        return FactorGroundingResult(
            llm_ran=True,
            checklist=checklist,
            matches=turn_matches,
            log={
                "llm_ran": True,
                "error": str(exc),
                "candidate_ids": candidate_ids,
                "accepted": [],
                "dropped": [],
            },
        )

    payload = _extract_json_object(raw or "")
    if not payload or not isinstance(payload.get("matches"), list):
        return FactorGroundingResult(
            llm_ran=True,
            checklist=checklist,
            matches=turn_matches,
            log={
                "llm_ran": True,
                "error": "unparseable_json",
                "raw_response": (raw or "")[:500],
                "candidate_ids": candidate_ids,
                "accepted": [],
                "dropped": [],
            },
        )

    dropped: list[dict[str, str]] = []
    accepted = _accepted_factor_map(
        payload,
        candidates=candidates,
        checklist=checklist,
        turn_matches=turn_matches,
        source_message=source_message,
        span_decisions=span_decisions,
        dropped=dropped,
    )
    log: dict[str, Any] = {
        "llm_ran": True,
        "candidate_ids": candidate_ids,
        "accepted": [
            {"checklist_id": cid, "factors": factors}
            for cid, factors in accepted.items()
        ],
        "dropped": dropped,
    }
    if not accepted:
        return FactorGroundingResult(
            llm_ran=True,
            checklist=checklist,
            matches=turn_matches,
            log=log,
        )

    updated = _stamp_checklist(checklist, accepted)
    try:
        rematched = match_turn_to_factors(
            prior_checklist=prior_checklist,
            current_checklist=updated,
            source_message=source_message,
            span_decisions=span_decisions,
        )
    except Exception as exc:
        _log.exception("kg factor grounding rematch failed: %s", exc)
        log["error"] = str(exc)
        log["accepted"] = []
        return FactorGroundingResult(
            llm_ran=True,
            checklist=checklist,
            matches=turn_matches,
            log=log,
        )
    return FactorGroundingResult(
        llm_ran=True,
        checklist=updated,
        matches=rematched,
        log=log,
    )
