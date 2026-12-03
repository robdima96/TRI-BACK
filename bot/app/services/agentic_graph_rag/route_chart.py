"""Checklist writes from the route conversation agent.

Adds are stamped ``source=llm``. Delete and modify are refused for every row
this tool did not add, before ``apply_checklist_operations`` can restamp them.
Denied and unknown polarities require a real span hit in the current message.
"""

from __future__ import annotations

from typing import Any

from app.services.graphrag.schemas import FactorMatch
from app.services.rag.factor_matcher import merge_factor_states
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
    map_span_into_message,
    polarity_for_span,
)

MAX_NOTE_CHANGES_PER_TURN = 3


def _inventory_regex_span(text: str, factor: str) -> tuple[int, int] | None:
    """Longest positive-width inventory regex hit for ``factor``, else None.

    Kind-only patterns (empty ``patterns``) and threshold-gated factors are
    skipped. Equal lengths keep the earliest start. A zero-width hit is not
    support.
    """
    from app.services.graphrag.neo4j_config import DEFAULT_INVENTORY_PATH
    from app.services.rag.factor_patterns import (
        THRESHOLD_GATED_FACTORS,
        build_factor_patterns,
    )

    if not text or factor in THRESHOLD_GATED_FACTORS:
        return None
    best: tuple[int, int] | None = None
    for entry in build_factor_patterns(str(DEFAULT_INVENTORY_PATH)):
        if entry.factor_name != factor or not entry.patterns:
            continue
        for compiled in entry.patterns:
            for match in compiled.finditer(text):
                start, end = match.start(), match.end()
                if end <= start:
                    continue
                if best is None or (end - start, -start) > (best[1] - best[0], -best[0]):
                    best = (start, end)
    return best


def supported_polarity(message: str, factor: str) -> str | None:
    """Polarity of a real span hit. A miss, including a zero-width span, is None.

    Bare yes/no is not support. ``polarity_for_factor_reply`` is not used.
    When the question-spec synonym span misses, a positive-width inventory
    regex for that factor counts. The factor-name fallback still runs when
    neither span hits.
    """
    from app.orchestrator.factor_answers import _synonym_span
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec

    spec = get_factor_question_spec(factor)
    if spec is None:
        return None
    text = message or ""
    span = _synonym_span(text, spec)
    if span is None:
        span = _inventory_regex_span(text, spec.factor)
    if span is None:
        mapped, start, end = map_span_into_message(factor, 0, len(factor), text)
        if mapped != text:
            return None
        span = (start, end)
        text = mapped
    if span[1] <= span[0]:
        return None
    return polarity_for_span(text, span[0], span[1])


def apply_route_chart_write(state: dict[str, Any], operations: list[Any]) -> dict[str, Any]:
    """Apply at most three supported changes. Returns an audit log."""
    from app.services.intake_enricher import _validate_operation, apply_checklist_operations

    message = str(state.get("message_normalized") or state.get("message") or "")
    checklist = [dict(row) for row in (state.get("clinical_checklist") or [])]
    by_id = {str(row.get("id")): row for row in checklist if row.get("id")}
    factor_states = dict(state.get("factor_states") or {})
    log: list[dict[str, Any]] = []
    accepted_ops = []
    polarity_hits: list[tuple[str, str]] = []
    accepted = 0

    for raw in operations if isinstance(operations, list) else []:
        if accepted >= MAX_NOTE_CHANGES_PER_TURN:
            log.append(_row_log(raw, outcome="rejected", reason="too_many"))
            continue
        if not isinstance(raw, dict):
            log.append({"outcome": "rejected", "reason": "unusable"})
            continue
        if str(raw.get("op") or "") == "set_polarity":
            entry, hit = _polarity_change(raw, message=message, factor_states=factor_states)
            log.append(entry)
            if hit is not None:
                polarity_hits.append(hit)
                factor_states = _store_polarity(factor_states, hit[0], hit[1], message)
                accepted += 1
            continue
        if str(raw.get("op") or "") in {"delete", "modify"}:
            row_id = str(raw.get("id") or "").strip()
            row = by_id.get(row_id)
            previous = str((row or {}).get("text") or "")
            if row is None or str(row.get("source") or "") != "llm":
                log.append(
                    _row_log(
                        raw,
                        outcome="rejected",
                        reason="not_tool_row",
                        previous_text=previous,
                        row_id=row_id,
                    )
                )
                continue
        op = _validate_operation(raw)
        if op is None:
            log.append(_row_log(raw, outcome="rejected", reason="invalid_operation"))
            continue
        accepted_ops.append(op)
        accepted += 1

    if accepted_ops:
        resulting, applied, modified, deleted, rejected = apply_checklist_operations(
            checklist,
            accepted_ops,
            source="llm",
        )
        state["clinical_checklist"] = resulting
        for item in applied:
            log.append(
                {
                    "op": "add",
                    "id": item.id,
                    "kind": item.kind,
                    "label": item.label,
                    "text": item.text,
                    "outcome": "accepted",
                }
            )
        for item in modified:
            before = item.get("before") if isinstance(item, dict) else None
            after = item.get("after") if isinstance(item, dict) else None
            previous = str(before.get("text") or "") if isinstance(before, dict) else ""
            updated = str(after.get("text") or "") if isinstance(after, dict) else ""
            log.append(
                {
                    "op": "modify",
                    "id": item.get("id") if isinstance(item, dict) else "",
                    "previous_text": previous,
                    "text": updated,
                    "outcome": "accepted",
                    "reason": str(item.get("reason") or "") if isinstance(item, dict) else "",
                }
            )
        for item in deleted:
            before = item.get("before") if isinstance(item, dict) else None
            previous = ""
            if isinstance(before, dict):
                previous = str(before.get("text") or "")
            log.append(
                {
                    "op": "delete",
                    "id": item.get("id") if isinstance(item, dict) else "",
                    "previous_text": previous,
                    "outcome": "accepted",
                    "reason": str(item.get("reason") or "") if isinstance(item, dict) else "",
                }
            )
        for item in rejected:
            if not isinstance(item, dict):
                continue
            entry: dict[str, Any] = {
                "op": str(item.get("op") or ""),
                "id": str(item.get("id") or ""),
                "previous_text": "",
                "outcome": "rejected",
                "reason": str(item.get("reject_reason") or "rejected"),
            }
            if item.get("text"):
                entry["text"] = str(item.get("text") or "")
            log.append(entry)
        from app.services.rag.factor_matcher import match_turn_to_factors
        from app.services.rag.llm_factor_grounder import ground_unmatched_deltas_to_kg

        source_message = message or None
        turn_matches = match_turn_to_factors(
            prior_checklist=checklist,
            current_checklist=resulting,
            source_message=source_message,
        )
        grounding = ground_unmatched_deltas_to_kg(
            checklist=resulting,
            prior_checklist=checklist,
            turn_matches=turn_matches,
            source_message=source_message,
            span_decisions=None,
        )
        if grounding.checklist is not None:
            state["clinical_checklist"] = grounding.checklist
        factor_states = merge_factor_states(factor_states, list(grounding.matches or []))
    if polarity_hits or accepted_ops:
        state["factor_states"] = factor_states
        from app.orchestrator.nodes import evaluate_coverage_node

        evaluate_coverage_node(state)
    else:
        state["factor_states"] = factor_states
    return {"log": log, "accepted": accepted}


def _store_polarity(
    factor_states: dict[str, str],
    factor: str,
    polarity: str,
    message: str,
) -> dict[str, str]:
    if polarity == FACTOR_STATE_UNKNOWN:
        out = dict(factor_states)
        out[factor] = FACTOR_STATE_UNKNOWN
        return out
    match = FactorMatch(
        checklist_item={
            "text": message,
            "kind": "factor",
            "source": "llm",
            "label": factor,
        },
        factor_name=factor,
        polarity=polarity,  # type: ignore[arg-type]
    )
    return merge_factor_states(factor_states, [match])


def _polarity_change(
    raw: dict[str, Any],
    *,
    message: str,
    factor_states: dict[str, str],
) -> tuple[dict[str, Any], tuple[str, str] | None]:
    factor = str(raw.get("factor") or "").strip()
    claimed = str(raw.get("polarity") or "").strip()
    base = {"op": "set_polarity", "factor": factor, "polarity": claimed}
    if claimed not in {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED, FACTOR_STATE_UNKNOWN}:
        return {**base, "outcome": "rejected", "reason": "invalid_polarity"}, None
    supported = supported_polarity(message, factor)
    if supported is None:
        return {**base, "outcome": "rejected", "reason": "not_in_message"}, None
    if supported != claimed:
        return {**base, "outcome": "rejected", "reason": "polarity_mismatch"}, None
    current = factor_states.get(factor)
    if current == claimed:
        return {**base, "outcome": "rejected", "reason": "no_change"}, None
    if current == FACTOR_STATE_AFFIRMED and claimed != FACTOR_STATE_AFFIRMED and supported != claimed:
        return {**base, "outcome": "rejected", "reason": "affirmed_protected"}, None
    return {**base, "outcome": "accepted", "reason": str(raw.get("reason") or "")}, (factor, claimed)


def _row_log(
    raw: Any,
    *,
    outcome: str,
    reason: str,
    previous_text: str = "",
    row_id: str = "",
) -> dict[str, Any]:
    op = str(raw.get("op") or "") if isinstance(raw, dict) else ""
    return {
        "op": op,
        "id": row_id or (str(raw.get("id") or "") if isinstance(raw, dict) else ""),
        "previous_text": previous_text,
        "outcome": outcome,
        "reason": reason,
    }
