"""Graph-guarded patient-question answers (Vertex, packet-constrained).

The packet names factors, intents, and graph links
(``factor -[RELATION]-> condition``). It does not paste source paragraphs.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.config import settings
from app.orchestrator.intake_slots import question_template
from app.schemas import ChecklistItem
from app.services.agentic_graph_rag.ontology import (
    get_factor_question_spec,
    load_ontology,
)
from app.services.generator import generate_from_messages, generator_model_configured
from app.services.rag.factor_matcher import match_checklist_to_factors
from app.services.rag.factor_patterns import load_factor_names
from app.services.graphrag.neo4j_config import DEFAULT_INVENTORY_PATH

_log = logging.getLogger(__name__)

CANNED_QUESTION_BRIEF = (
    "I can only use the screening topics in this tool — I'll keep going with the next question."
)

PATIENT_ANSWER_MAX_NEW_TOKENS = 512
PATIENT_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {"answer": {"type": "STRING"}},
    "required": ["answer"],
}

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)
_SLOT_NAMES: frozenset[str] = frozenset(
    {
        "age",
        "sex",
        "comorbidities",
        "symptom_anchor",
        "symptom_duration",
        "symptom_severity",
        "symptom_quality",
        "provocative",
        "palliative",
    }
)

_ANSWER_RULES = (
    "Answer in 1-3 sentences using ONLY the knowledge-graph packet below.\n"
    "Never recommend the emergency department, urgent care, self-care, or any "
    "disposition. Never invent medications or tell the patient to do a self-exam.\n"
    "If they ask what you mean or 'like what', give 2-4 examples from the packet "
    "that match the current topic, then stop.\n"
    "Do not treat their question as answering the screening item."
)


_MAX_PATHS_PER_FACTOR = 4


def _ontology_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    ont = load_ontology()
    factors = tuple(ont.all_factors) if ont.all_factors else load_factor_names(
        str(DEFAULT_INVENTORY_PATH)
    )
    conditions = tuple(ont.conditions or ())
    return factors, conditions


def _names_mentioned(text: str, names: tuple[str, ...]) -> list[str]:
    folded = text.casefold()
    hits: list[str] = []
    for name in sorted(names, key=len, reverse=True):
        token = name.strip()
        if len(token) < 4:
            continue
        if token.casefold() in folded:
            hits.append(token)
    return hits


def _match_question_factors(question: str) -> list[str]:
    text = (question or "").strip()
    if not text:
        return []
    names: list[str] = []
    try:
        hits = match_checklist_to_factors(
            [
                ChecklistItem(
                    text=text,
                    kind="other",
                    source="patient_question",
                    label="question",
                )
            ],
        )
        names.extend(h.factor_name for h in hits if h.factor_name)
    except Exception as exc:  # noqa: BLE001
        _log.debug("question brief matcher failed: %s", exc)
    factors, conditions = _ontology_names()
    names.extend(_names_mentioned(text, factors))
    names.extend(_names_mentioned(text, conditions))
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def _path_line(seg: Any) -> str:
    """One graph link. Source paragraph text is not included."""
    factor = getattr(seg, "factor", "") or ""
    condition = getattr(seg, "condition", "") or ""
    relationship = getattr(seg, "relationship", "") or ""
    if not factor or not condition or not relationship:
        return ""
    mediator = getattr(seg, "mediator", None)
    if getattr(seg, "via_mediation", False) and mediator:
        return f"{factor} -[{relationship}]-> {mediator} -> {condition}"
    return f"{factor} -[{relationship}]-> {condition}"


def _factor_path_lines(factor: str) -> str:
    """Unique path lines for one factor, capped so the packet stays short."""
    if not settings.graphrag_load:
        return ""
    try:
        from app.services.graphrag import get_graph_client

        segs = get_graph_client().paths_for_factors([factor])
    except Exception as exc:  # noqa: BLE001
        _log.debug("question packet graph lookup failed for %s: %s", factor, exc)
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for seg in segs:
        line = _path_line(seg)
        if not line or line in seen:
            continue
        seen.add(line)
        lines.append(line)
        if len(lines) >= _MAX_PATHS_PER_FACTOR:
            break
    return "; ".join(lines)


def _slot_question(slot: str | None) -> str:
    if not slot or slot not in _SLOT_NAMES:
        return ""
    return question_template(slot)  # type: ignore[arg-type]


def _inventory_block() -> str:
    ont = load_ontology()
    lines = [
        f"GRAPH VERSION: {ont.graph_version}",
        "CONDITIONS: " + ", ".join(ont.conditions or ()),
        "SCREENING FACTORS (name — intent):",
    ]
    specs = ont.factor_specs or {}
    if specs:
        for name, spec in specs.items():
            intent = (spec.intent or "").strip()
            lines.append(f"- {name} — {intent}" if intent else f"- {name}")
    else:
        for name in ont.all_factors or ():
            lines.append(f"- {name}")
    return "\n".join(lines)


def _normalize_asked_factors(
    asked_factor: str | None,
    asked_factors: list[str] | tuple[str, ...] | None,
) -> list[str]:
    out: list[str] = []
    for raw in asked_factors or ():
        name = str(raw or "").strip()
        if name and name not in out:
            out.append(name)
    if asked_factor:
        single = asked_factor.strip()
        if single and single not in out:
            out.insert(0, single)
    return out


def _current_topic_block(
    *,
    asked_factor: str | None,
    asked_factors: list[str] | tuple[str, ...] | None = None,
    last_asked_slot: str | None,
) -> str:
    lines: list[str] = []
    targets = _normalize_asked_factors(asked_factor, asked_factors)
    if len(targets) > 1:
        lines.append("Current graph factor bundle: " + ", ".join(targets))
    for target in targets:
        spec = get_factor_question_spec(target)
        lines.append(f"Current graph factor: {target}")
        if spec:
            if spec.intent:
                lines.append(f"Intent: {spec.intent.strip()}")
            if spec.fallback:
                lines.append(f"Fallback question: {spec.fallback.strip()}")
            if spec.synonyms:
                lines.append("Synonyms: " + "; ".join(spec.synonyms))
        path = _factor_path_lines(target)
        if path:
            lines.append(f"Graph links: {path}")
    if last_asked_slot:
        lines.append(f"Current intake slot: {last_asked_slot}")
        template = _slot_question(last_asked_slot)
        if template:
            lines.append(f"Slot question: {template}")
    if not lines:
        lines.append("Current topic: (none highlighted)")
    return "\n".join(lines)


def build_question_graph_packet(
    question_spans: list[str],
    *,
    asked_factor: str | None = None,
    asked_factors: list[str] | tuple[str, ...] | None = None,
    last_asked_slot: str | None = None,
    query_embedding: list[float] | None = None,
) -> str:
    """Compact knowledge-graph context the generator may use to answer."""
    del query_embedding
    question = " ".join(s.strip() for s in question_spans if s and s.strip()).strip()
    targets = _normalize_asked_factors(asked_factor, asked_factors)
    parts = [
        _current_topic_block(
            asked_factor=asked_factor,
            asked_factors=targets,
            last_asked_slot=last_asked_slot,
        ),
        _inventory_block(),
    ]
    matched = _match_question_factors(question) if question else []
    for target in reversed(targets):
        if target not in matched:
            matched = [target, *matched]
    extra_paths: list[str] = []
    for name in matched[: max(4, len(targets))]:
        lines = _factor_path_lines(name)
        if lines:
            extra_paths.append(f"- {name}: {lines}")
    if extra_paths:
        parts.append("Matched factor links:\n" + "\n".join(extra_paths))
    return "\n\n".join(parts)


def _extract_answer_json(raw: str) -> str | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    payload: dict[str, Any] | None = None
    try:
        data = json.loads(cleaned)
        payload = data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
                payload = data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                payload = None
    if not payload:
        return None
    answer = str(payload.get("answer") or "").strip()
    return answer or None


def _qa_prompt(question: str, packet: str) -> str:
    return (
        "You answer a patient's clarifying question during musculoskeletal screening.\n"
        f"{_ANSWER_RULES}\n\n"
        f"Patient question: {question}\n\n"
        f"Knowledge-graph packet:\n{packet}\n\n"
        'Return JSON only: {"answer": "one to three sentences"}'
    )


def answer_patient_question(
    question_spans: list[str],
    *,
    asked_factor: str | None = None,
    asked_factors: list[str] | tuple[str, ...] | None = None,
    last_asked_slot: str | None = None,
    query_embedding: list[float] | None = None,
    packet: str | None = None,
) -> str:
    """One Vertex call constrained by the graph packet. Canned if the generator is down."""
    question = " ".join(s.strip() for s in question_spans if s and s.strip()).strip()
    if not question:
        return CANNED_QUESTION_BRIEF
    if not generator_model_configured():
        return CANNED_QUESTION_BRIEF
    graph_packet = packet or build_question_graph_packet(
        question_spans,
        asked_factor=asked_factor,
        asked_factors=asked_factors,
        last_asked_slot=last_asked_slot,
        query_embedding=query_embedding,
    )
    try:
        raw = generate_from_messages(
            [{"role": "user", "content": _qa_prompt(question, graph_packet)}],
            max_new_tokens=PATIENT_ANSWER_MAX_NEW_TOKENS,
            temperature=0.15,
            response_mime_type="application/json",
            response_schema=PATIENT_ANSWER_SCHEMA,
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("patient question LLM failed: %s", exc)
        return CANNED_QUESTION_BRIEF
    answer = _extract_answer_json(raw)
    return answer or CANNED_QUESTION_BRIEF


def build_question_brief(
    question_spans: list[str],
    *,
    asked_factor: str | None = None,
    asked_factors: list[str] | tuple[str, ...] | None = None,
    last_asked_slot: str | None = None,
    query_embedding: list[float] | None = None,
) -> str:
    """Graph-guarded LLM answer; canned copy only when the generator is unavailable."""
    return answer_patient_question(
        question_spans,
        asked_factor=asked_factor,
        asked_factors=asked_factors,
        last_asked_slot=last_asked_slot,
        query_embedding=query_embedding,
    )
