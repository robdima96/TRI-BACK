"""AMIE Step 1 — Unified Analyze & Ground over the Knowledge Graph.

Single structured LLM call per active intake turn that:
- Optionally collects advisory hints from config-toggled local encoders
  (GliNER spans and SaT/miniBERT utterance splits, gated by
  ``TRI_BACK_LOCAL_ENCODERS``) without ever auto-committing them to
  ``clinical_checklist`` or ``factor_states``.
- Grounds the patient's latest message into canonical HPI ``chart_updates``
  (``kind=slot, label=slot``) and canonical KG ``factor_updates``
  (``affirmed`` | ``denied`` | ``unknown``), plus ``symptoms_changed`` and
  ``patient_question``.
- Runs a deterministic Verification Gate immediately after JSON parsing:
  1. Ontology membership normalization & hallucination rejection
  2. Numeric/wording threshold gating from ``DomainPack.threshold_rules``
  3. Span polarity check (via ``factor_polarity``) & bare yes/no/unsure
     backfill for ``asked_factors``
  4. Clean merge into ``clinical_checklist``, ``factor_states``, and
     ``matched_factors`` with a full audit ``extraction_entry``
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.config import settings
from app.domains import (
    DomainPack,
    EntailmentRule,
    ThresholdRule,
    get_domain_pack,
    pack_from_state,
)
from app.orchestrator.checklist import (
    ensure_checklist_ids,
    format_checklist_summary,
    merge_checklist_items,
)
from app.orchestrator.messages import recent_conversation_turns
from app.schemas import ChecklistItem
from app.services.amie_kg.json_utils import _first_json_object
from app.services.amie_kg.llm_adapter import call_llm_model
from app.services.generator import generate_from_messages
from app.services.generator_backends import GenerationEmptyError, current_turn_usage
from app.services.gliner_ner import gliner_items_from_text
from app.services.graphrag.factor_utils import (
    VALID_FACTOR_POLARITIES,
    normalize_factor_states,
)
from app.services.graphrag.ontology import RedFlagOntology
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
    map_span_into_message,
    polarity_for_span,
)
from app.services.utterance_spans import classify_utterance

_log = logging.getLogger(__name__)

ANALYZE_MAX_NEW_TOKENS = 4096
_SCHEMA_EXPECTED_KEYS: frozenset[str] = frozenset(
    {
        "thought",
        "chart_updates",
        "factor_updates",
        "symptoms_changed",
        "patient_question",
    }
)


def _valid_chart_slots_for_pack(pack: DomainPack) -> tuple[str, ...]:
    names = list(pack.hpi_slot_names)
    for extra in ("symptom", "trigger", "other"):
        if extra not in names:
            names.append(extra)
    return tuple(names)


def build_analyze_schema(pack: DomainPack | None = None) -> dict[str, Any]:
    """Build the Step 1 JSON schema with canonical HPI slot enum derived from ``pack``."""
    active_pack = pack if pack is not None else get_domain_pack()
    slot_enum = list(_valid_chart_slots_for_pack(active_pack))
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "chart_updates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "slot": {"type": "string", "enum": slot_enum},
                        "text": {"type": "string"},
                        "verbatim": {"type": "string"},
                    },
                    "required": ["slot", "text", "verbatim"],
                },
            },
            "factor_updates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "factor": {"type": "string"},
                        "state": {
                            "type": "string",
                            "enum": [
                                FACTOR_STATE_AFFIRMED,
                                FACTOR_STATE_DENIED,
                                FACTOR_STATE_UNKNOWN,
                            ],
                        },
                        "evidence_span": {"type": "string"},
                    },
                    "required": ["factor", "state", "evidence_span"],
                },
            },
            "symptoms_changed": {"type": "boolean"},
            "patient_question": {"type": "string"},
        },
        "required": [
            "thought",
            "chart_updates",
            "factor_updates",
            "symptoms_changed",
            "patient_question",
        ],
    }


ANALYZE_SCHEMA: dict[str, Any] = build_analyze_schema()


class AnalyzeFailedError(RuntimeError):
    """Raised when AMIE Step 1 cannot obtain valid structured JSON after retry."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: str = "",
        attempts: int = 0,
        retry_reasons: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.attempts = attempts
        self.retry_reasons = list(retry_reasons)


@dataclass
class AnalyzeResult:
    """Verified output of AMIE Step 1 (``analyze_and_ground_turn``)."""

    thought: str
    clinical_checklist: list[dict[str, Any]]
    factor_states: dict[str, str]
    matched_factors: list[str]
    symptoms_changed: bool
    patient_question: str
    suggested_spans: list[dict[str, Any]] = field(default_factory=list)
    utterance_hints: dict[str, Any] = field(default_factory=dict)
    extraction_entry: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Compact deterministic threshold gate
# ---------------------------------------------------------------------------

_AGE_EXPLICIT_RE = re.compile(
    r"(?:\b(?:i(?:'m|\s+am)|age(?:\s+is|:)?|aged)\s+(\d{1,3})\b"
    r"(?!\s*(?:/\s*10|out\s+of\s+10|days?|weeks?|months?|hours?|mins?|minutes?|lbs?|kg|pounds?|mg|ml))"
    r"|\b(\d{1,3})\s*(?:-\s*)?(?:years?\s*old|y/?o|yrs?\s*old)\b"
    r"|\b(\d{1,3})\s*[mf]\b)",
    re.IGNORECASE,
)
_BARE_INT_RE = re.compile(r"^\s*(\d{1,3})\s*$")
_PAIN_SCALE_RE = re.compile(r"\b(\d{1,2})\s*(?:/\s*10|out\s+of\s+10)\b", re.IGNORECASE)
_SHORT_SCORE_RE = re.compile(
    r"\b(10|[0-9])\b(?!\s*(?:days?|weeks?|months?|years?|hours?|mins?|minutes?|ago|times|y/?o|yrs?|lbs?|kg|mg|ml))",
    re.IGNORECASE,
)


@lru_cache(maxsize=32)
def _compiled_rule_pattern(pattern: str) -> re.Pattern[str] | None:
    cleaned = (pattern or "").strip()
    if not cleaned:
        return None
    return re.compile(cleaned, re.IGNORECASE)


def _extract_numeric_age(
    user_message: str,
    chart_updates: Sequence[Mapping[str, Any]] = (),
    *,
    slot_name: str = "age",
) -> int | None:
    """Parse an explicit numeric age (1..120) from age chart updates or user text."""
    want_slot = slot_name.casefold()
    for upd in chart_updates:
        if str(upd.get("slot") or "").strip().casefold() != want_slot:
            continue
        for field_name in ("text", "verbatim"):
            raw = str(upd.get(field_name) or "")
            for m in re.finditer(r"\b(\d{1,3})\b", raw):
                val = int(m.group(1))
                if 1 <= val <= 120:
                    return val
    text = (user_message or "").strip()
    if not text:
        return None
    for m in _AGE_EXPLICIT_RE.finditer(text):
        raw_num = next((g for g in m.groups() if g is not None), None)
        if raw_num is not None:
            val = int(raw_num)
            if 1 <= val <= 120:
                return val
    bare = _BARE_INT_RE.match(text)
    if bare:
        val = int(bare.group(1))
        if 1 <= val <= 120:
            return val
    return None


def _extract_pain_score(
    user_message: str,
    chart_updates: Sequence[Mapping[str, Any]] = (),
    *,
    slot_name: str = "symptom_severity",
) -> int | None:
    """Parse a 0..10 numeric pain rating from severity chart updates or user text."""
    want_slot = slot_name.casefold()
    scores: list[int] = []
    texts: list[str] = []
    for upd in chart_updates:
        if str(upd.get("slot") or "").strip().casefold() == want_slot:
            for field_name in ("text", "verbatim"):
                val = str(upd.get(field_name) or "").strip()
                if val:
                    texts.append(val)
    if (user_message or "").strip():
        texts.append(user_message.strip())

    for raw in texts:
        bare = _BARE_INT_RE.match(raw)
        if bare:
            n = int(bare.group(1))
            if 0 <= n <= 10:
                scores.append(n)
        for m in _PAIN_SCALE_RE.finditer(raw):
            n = int(m.group(1))
            if 0 <= n <= 10:
                scores.append(n)
        if not scores and len(raw.split()) <= 8:
            for m in _SHORT_SCORE_RE.finditer(raw):
                n = int(m.group(1))
                if 0 <= n <= 10:
                    scores.append(n)
    return max(scores) if scores else None


def _evaluate_threshold_rule(
    rule: ThresholdRule,
    user_message: str,
    chart_updates: Sequence[Mapping[str, Any]] = (),
) -> str | None:
    slot_name = (rule.slot or "").strip()
    if rule.kind == "age":
        target_slot = slot_name or "age"
        target_cf = target_slot.casefold()
        age = _extract_numeric_age(user_message, chart_updates, slot_name=target_slot)
        if age is not None:
            return FACTOR_STATE_AFFIRMED if rule.matches_value(age) else FACTOR_STATE_DENIED
        combined = " ".join(
            [user_message or ""]
            + [
                f"{u.get('text') or ''} {u.get('verbatim') or ''}"
                for u in chart_updates
                if str(u.get("slot") or "").strip().casefold() == target_cf
            ]
        )
        affirm_re = _compiled_rule_pattern(rule.affirm_word_pattern)
        if affirm_re is not None:
            m_over = affirm_re.search(combined)
            if m_over:
                pol = polarity_for_span(combined, m_over.start(), m_over.end())
                return FACTOR_STATE_DENIED if pol == FACTOR_STATE_DENIED else FACTOR_STATE_AFFIRMED
        deny_re = _compiled_rule_pattern(rule.deny_word_pattern)
        if deny_re is not None and deny_re.search(combined):
            return FACTOR_STATE_DENIED
        return None

    if rule.kind == "pain_scale":
        target_slot = slot_name or "symptom_severity"
        target_cf = target_slot.casefold()
        score = _extract_pain_score(user_message, chart_updates, slot_name=target_slot)
        if score is not None:
            return FACTOR_STATE_AFFIRMED if rule.matches_value(score) else FACTOR_STATE_DENIED
        combined = " ".join(
            [user_message or ""]
            + [
                f"{u.get('text') or ''} {u.get('verbatim') or ''}"
                for u in chart_updates
                if str(u.get("slot") or "").strip().casefold() == target_cf
            ]
        )
        affirm_re = _compiled_rule_pattern(rule.affirm_word_pattern)
        if affirm_re is not None:
            m_sev = affirm_re.search(combined)
            if m_sev:
                pol = polarity_for_span(combined, m_sev.start(), m_sev.end())
                if pol == FACTOR_STATE_DENIED:
                    return FACTOR_STATE_DENIED
                if pol == FACTOR_STATE_AFFIRMED:
                    return FACTOR_STATE_AFFIRMED
                return None
        deny_re = _compiled_rule_pattern(rule.deny_word_pattern)
        if deny_re is not None and deny_re.search(combined):
            return FACTOR_STATE_DENIED
        return None

    return FACTOR_STATE_AFFIRMED


def passes_threshold_gate(
    factor: str,
    user_message: str,
    chart_updates: Sequence[Mapping[str, Any]] = (),
    *,
    pack: DomainPack | None = None,
) -> str | None:
    """Deterministic threshold verifier driven by ``DomainPack.threshold_rules``.

    Returns:
    - ``"affirmed"`` when threshold criteria are met (or for non-threshold factors).
    - ``"denied"`` when numeric/wording evidence directly contradicts the threshold
      (e.g. age <= 50, pain < 7/10, or mild/moderate wording).
    - ``None`` when no supporting threshold evidence is present (drop an affirm).
    """
    active_pack = pack if pack is not None else get_domain_pack()
    norm_factor = str(factor or "").strip().casefold()
    for rule in active_pack.threshold_rules:
        if rule.factor.casefold() == norm_factor:
            return _evaluate_threshold_rule(rule, user_message, chart_updates)
    return FACTOR_STATE_AFFIRMED


# ---------------------------------------------------------------------------
# Bare yes / no / unsure detection
# ---------------------------------------------------------------------------

_BARE_UNSURE_RE = re.compile(
    r"^\s*(?:"
    r"(?:i(?:'m|\s+am)\s+)?not\s+(?:really\s+)?(?:sure|certain)|"
    r"(?:i(?:'m|\s+am)\s+)?unsure|"
    r"(?:i(?:'m|\s+am)\s+)?uncertain|"
    r"(?:i\s+)?(?:don'?t|do\s+not)\s+know|"
    r"idk|"
    r"(?:i\s+have\s+)?no\s+idea|"
    r"(?:i\s+)?(?:can'?t|cannot)\s+(?:tell|say)|"
    r"hard\s+to\s+(?:say|tell)|"
    r"n/?a|"
    r"\?+"
    r")\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_BARE_NO_RE = re.compile(
    r"^\s*(?:"
    r"(?:no|nope|nah|n)(?:\s*[,.\-]\s*(?:"
    r"i\s+(?:haven'?t|have\s+not|don'?t|do\s+not|didn'?t|did\s+not|am\s+not|'m\s+not)"
    r"(?:\s+(?:had|have|noticed|experienced)(?:\s+(?:any|that|those|them))?)?|"
    r"not\s+really|none(?:\s+of\s+(?:those|them))?|never|nothing(?:\s+like\s+that)?"
    r"))?|"
    r"not\s+really|"
    r"none(?:\s+of\s+(?:those|them))?|"
    r"neither(?:\s+of\s+(?:those|them))?|"
    r"never|"
    r"nothing\s+like\s+that|"
    r"i\s+(?:haven'?t|have\s+not|don'?t|do\s+not|didn'?t|did\s+not)"
    r"(?:\s+(?:had|have|noticed|think\s+so)(?:\s+(?:any|that|those|them))?)?|"
    r"not\s+that\s+i\s+know(?:\s+of)?"
    r")\s*[.!]*\s*$",
    re.IGNORECASE,
)

_BARE_YES_RE = re.compile(
    r"^\s*(?:"
    r"(?:yes|yeah|yep|yup|yea|y)(?:\s*[,.\-]\s*(?:"
    r"i\s+(?:do|have|did|am|'m)|definitely|a\s+(?:little|bit)|sometimes|all\s+of\s+them|both"
    r"))?|"
    r"(?:yes|yeah|yep|yup|yea)\s+i\s+(?:do|have|did|am)|"
    r"i\s+(?:do|have|did|think\s+so)|"
    r"a\s+(?:little|bit)|"
    r"sometimes|"
    r"definitely|"
    r"all\s+of\s+them|"
    r"both(?:\s+of\s+them)?"
    r")\s*[.!]*\s*$",
    re.IGNORECASE,
)


def _detect_bare_reply_polarity(text: str) -> str | None:
    """Return ``affirmed``/``denied``/``unknown`` iff ``text`` is a bare reply."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if _BARE_UNSURE_RE.match(cleaned):
        return FACTOR_STATE_UNKNOWN
    if _BARE_NO_RE.match(cleaned):
        return FACTOR_STATE_DENIED
    if _BARE_YES_RE.match(cleaned):
        return FACTOR_STATE_AFFIRMED
    return None


# ---------------------------------------------------------------------------
# Optional config-toggled local encoder hints (advisory only)
# ---------------------------------------------------------------------------


def collect_local_hints(
    message_normalized: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect optional advisory hints from GliNER and SaT/miniBERT.

    Strictly gated by ``settings.local_encoders_load`` (``TRI_BACK_LOCAL_ENCODERS``).
    Never mutates ``clinical_checklist`` or ``factor_states``.
    When ``local_encoders_load`` is ``False``, this is a zero-cost no-op returning ``([], {})``.
    """
    text = (message_normalized or "").strip()
    if not text or not settings.local_encoders_load:
        return [], {}

    suggested_spans: list[dict[str, Any]] = []
    raw_spans = gliner_items_from_text(text)
    for span in raw_spans or ():
        if not isinstance(span, Mapping):
            continue
        span_text = str(span.get("text") or "").strip()
        if not span_text:
            continue
        entry: dict[str, Any] = {
            "text": span_text,
            "label": str(span.get("label") or ""),
        }
        if isinstance(span.get("start"), int) and not isinstance(span.get("start"), bool):
            entry["start"] = span["start"]
        if isinstance(span.get("end"), int) and not isinstance(span.get("end"), bool):
            entry["end"] = span["end"]
        suggested_spans.append(entry)

    utterance_hints: dict[str, Any] = {}
    analysis = classify_utterance(text)
    if isinstance(analysis, Mapping):
        utterance_hints = dict(analysis)
    elif analysis is not None:
        utterance_hints = analysis.to_dict()

    return suggested_spans, utterance_hints


# ---------------------------------------------------------------------------
# Prompt construction helpers
# ---------------------------------------------------------------------------


def _extract_user_message(state: Mapping[str, Any]) -> str:
    for key in ("message_normalized", "message"):
        val = str(state.get(key) or "").strip()
        if val:
            return val
    for msg in reversed(state.get("messages") or ()):
        role = (
            str(msg.get("role") or "")
            if isinstance(msg, Mapping)
            else str(getattr(msg, "type", "") or "")
        ).casefold()
        if role in {"user", "human"}:
            content = (
                str(msg.get("content") or "")
                if isinstance(msg, Mapping)
                else str(getattr(msg, "content", "") or "")
            ).strip()
            if content:
                return content
    return ""


def _asked_factors_from_state(
    state: Mapping[str, Any],
    ontology: RedFlagOntology,
) -> list[str]:
    canonical_by_cf = {f.casefold(): f for f in ontology.all_factors}
    out: list[str] = []
    raw_list = state.get("asked_factors")
    if isinstance(raw_list, (list, tuple)):
        for raw in raw_list:
            cleaned = str(raw or "").strip()
            if not cleaned:
                continue
            canon = canonical_by_cf.get(cleaned.casefold())
            if canon and canon not in out:
                out.append(canon)
    return out


def _asked_slots_from_state(state: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    raw = state.get("slots_being_asked")
    if isinstance(raw, (list, tuple)):
        for item in raw:
            val = str(item or "").strip()
            if val and val not in out:
                out.append(val)
    return out


def _format_kg_factor_vocabulary(ontology: RedFlagOntology) -> str:
    lines: list[str] = []
    for factor in ontology.all_factors:
        spec = ontology.get_factor_question_spec(factor)
        syns = [s.strip() for s in (spec.synonyms if spec else ()) if s and s.strip()]
        if syns:
            lines.append(f"- {factor} (e.g., {', '.join(syns)})")
        else:
            lines.append(f"- {factor}")
    return "\n".join(lines) if lines else "(none)"


def _format_current_chart(
    checklist: Sequence[Mapping[str, Any]],
    factor_states: Mapping[str, str],
) -> str:
    checklist_block = format_checklist_summary(
        checklist,
        empty_text="  (empty)",
        default_tag="other",
    )
    affirmed = sorted(k for k, v in factor_states.items() if v == FACTOR_STATE_AFFIRMED)
    denied = sorted(k for k, v in factor_states.items() if v == FACTOR_STATE_DENIED)
    unknown = sorted(k for k, v in factor_states.items() if v == FACTOR_STATE_UNKNOWN)
    factor_block = (
        f"  affirmed: {', '.join(affirmed) if affirmed else '(none)'}\n"
        f"  denied: {', '.join(denied) if denied else '(none)'}\n"
        f"  unknown: {', '.join(unknown) if unknown else '(none)'}"
    )
    return f"Checklist:\n{checklist_block}\nFactor states:\n{factor_block}"


def _format_local_hints_block(
    suggested_spans: Sequence[Mapping[str, Any]],
    utterance_hints: Mapping[str, Any],
) -> str:
    if not suggested_spans and not utterance_hints:
        return ""
    lines = [
        "LOCAL ENCODER SUGGESTIONS (advisory only — oversee strictly against user text; "
        "accept into chart_updates/factor_updates, mark denied, or ignore noise):"
    ]
    if suggested_spans:
        lines.append("  GliNER candidate spans:")
        for span in suggested_spans:
            lines.append(
                f"    - text={span.get('text', '')!r} label={span.get('label', '')!r}"
            )
    if utterance_hints:
        pol = utterance_hints.get("polarity_spans") or []
        stmt = utterance_hints.get("statement_spans") or []
        ques = utterance_hints.get("question_spans") or []
        lines.append(
            f"  Utterance split: polarity={list(pol)!r}, "
            f"statements={list(stmt)!r}, questions={list(ques)!r}"
        )
    return "\n".join(lines) + "\n\n"


def build_analyze_messages(
    state: Mapping[str, Any],
    *,
    ontology: RedFlagOntology,
    message_normalized: str,
    pack: DomainPack | None = None,
    suggested_spans: Sequence[Mapping[str, Any]] = (),
    utterance_hints: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build the single structured prompt for AMIE Step 1 (Analyze & Ground)."""
    active_pack = pack if pack is not None else pack_from_state(state)
    recent_turns = recent_conversation_turns(
        state,
        max_turns=2,
        exclude_latest_user=message_normalized,
    )
    recent_block = (
        "\n".join(f"  {t['role']}: {t['content']}" for t in recent_turns)
        if recent_turns
        else "  (first turn — no prior exchanges)"
    )

    asked_factors = _asked_factors_from_state(state, ontology)
    asked_slots = _asked_slots_from_state(state)
    asked_factor_lines: list[str] = []
    for fac in asked_factors:
        spec = ontology.get_factor_question_spec(fac)
        intent = spec.intent.strip() if spec and spec.intent else ""
        asked_factor_lines.append(f"  - {fac}: {intent}" if intent else f"  - {fac}")
    asked_factors_text = "\n".join(asked_factor_lines) if asked_factor_lines else "  (none)"
    asked_slots_text = ", ".join(asked_slots) if asked_slots else "(none)"

    checklist = ensure_checklist_ids([dict(r) for r in (state.get("clinical_checklist") or ())])
    raw_states = {
        str(k): str(v).strip().casefold()
        for k, v in (state.get("factor_states") or {}).items()
        if str(k).strip()
    }
    chart_summary = _format_current_chart(checklist, raw_states)
    kg_vocab = _format_kg_factor_vocabulary(ontology)
    hpi_slots_text = ", ".join(_valid_chart_slots_for_pack(active_pack))
    hints_block = _format_local_hints_block(suggested_spans, utterance_hints or {})
    domain_addendum = active_pack.load_step1_addendum()
    domain_addendum_block = f"{domain_addendum}\n" if domain_addendum else ""
    domain_label = (active_pack.domain_label or "clinical").strip()

    prompt = (
        f"Task: Analyze the latest patient message in a {domain_label} triage intake and "
        "ground clinical facts into canonical HPI chart updates and Knowledge Graph (KG) "
        "factor states.\n"
        "Return ONLY one valid JSON object matching this exact schema:\n"
        "{\n"
        '  "thought": "<1-2 short sentences summarizing extracted facts>",\n'
        '  "chart_updates": [{"slot": "<slot>", "text": "<concise English fact>", "verbatim": "<exact quote from user message>"}],\n'
        '  "factor_updates": [{"factor": "<exact canonical KG factor>", "state": "affirmed"|"denied"|"unknown", "evidence_span": "<exact quote or bare_reply>"}],\n'
        '  "symptoms_changed": false,\n'
        '  "patient_question": ""\n'
        "}\n\n"
        "Extraction rules:\n"
        "1. factor_updates MUST use ONLY exact canonical factor names from the KG Factor Vocabulary below. Never invent new factor names.\n"
        "2. Strictly respect negation and uncertainty:\n"
        '   - Negated findings ("no fever", "haven\'t lost weight") MUST have state="denied" (never "affirmed") and MUST NOT be added as positive symptoms in chart_updates.\n'
        '   - Uncertain replies ("not sure", "I don\'t know") MUST have state="unknown".\n'
        '3. Resolve bare replies ("yes", "no", "not sure") directly against Last asked KG factor(s) using evidence_span="bare_reply".\n'
        f"{domain_addendum_block}"
        "- chart_updates: capture new HPI facts from THIS message only using one of the HPI slot names below. Use trigger for the event that started the pain, and provocative only for what currently makes it worse. Include exact verbatim quote from the user message.\n"
        "- symptoms_changed: true ONLY if the patient reports a new or worsening symptom in this message; otherwise false.\n"
        '- patient_question: copy the patient\'s direct clarifying question verbatim if they asked one; otherwise "".\n\n'
        f"HPI SLOTS:\n  {hpi_slots_text}\n\n"
        f"KG FACTOR VOCABULARY (canonical names):\n{kg_vocab}\n\n"
        f"CURRENT CHART SUMMARY:\n{chart_summary}\n\n"
        f"LAST ASKED TARGETS:\n"
        f"  Last asked HPI slot(s): {asked_slots_text}\n"
        f"  Last asked KG factor(s):\n{asked_factors_text}\n\n"
        f"{hints_block}"
        f"RECENT CONVERSATION CONTEXT:\n{recent_block}\n\n"
        f"LATEST PATIENT MESSAGE:\n  {message_normalized}\n"
    )
    return [{"role": "user", "content": prompt}]


# ---------------------------------------------------------------------------
# Token usage delta & JSON payload parsing
# ---------------------------------------------------------------------------


def _usage_delta(
    before: Mapping[str, int] | None,
    after: Mapping[str, int] | None,
) -> dict[str, int] | None:
    if after is None:
        return None
    if before is None:
        return {
            "prompt_tokens": int(after.get("prompt_tokens", 0)),
            "output_tokens": int(after.get("output_tokens", 0)),
            "total_tokens": int(after.get("total_tokens", 0)),
        }
    delta = {
        "prompt_tokens": max(0, int(after.get("prompt_tokens", 0)) - int(before.get("prompt_tokens", 0))),
        "output_tokens": max(0, int(after.get("output_tokens", 0)) - int(before.get("output_tokens", 0))),
        "total_tokens": max(0, int(after.get("total_tokens", 0)) - int(before.get("total_tokens", 0))),
    }
    if delta["prompt_tokens"] == 0 and delta["output_tokens"] == 0 and delta["total_tokens"] == 0:
        return None
    return delta


def _parse_analyze_payload(raw_text: str) -> dict[str, Any] | None:
    parsed = _first_json_object(raw_text or "")
    if not isinstance(parsed, dict):
        return None
    if not (set(parsed.keys()) & _SCHEMA_EXPECTED_KEYS):
        return None
    if "chart_updates" in parsed and parsed["chart_updates"] is not None:
        if not isinstance(parsed["chart_updates"], list):
            return None
    if "factor_updates" in parsed and parsed["factor_updates"] is not None:
        if not isinstance(parsed["factor_updates"], list):
            return None
    return parsed


# ---------------------------------------------------------------------------
# Deterministic Verification Gate & State Merge
# ---------------------------------------------------------------------------


def _normalize_chart_updates(
    raw_updates: Any,
    *,
    pack: DomainPack | None = None,
) -> tuple[list[dict[str, str]], list[ChecklistItem]]:
    accepted_audit: list[dict[str, str]] = []
    items: list[ChecklistItem] = []
    if not isinstance(raw_updates, list):
        return accepted_audit, items

    active_pack = pack if pack is not None else get_domain_pack()
    valid_by_cf = {
        name.casefold(): name for name in _valid_chart_slots_for_pack(active_pack)
    }

    for raw in raw_updates:
        if not isinstance(raw, Mapping):
            continue
        raw_slot = str(raw.get("slot") or "other").strip().casefold()
        slot = valid_by_cf.get(raw_slot, "other")
        text = " ".join(str(raw.get("text") or "").split()).strip()
        verbatim = " ".join(str(raw.get("verbatim") or "").split()).strip()
        if not text:
            continue
        if len(text) > 240:
            text = text[:237].rstrip() + "..."
        if len(verbatim) > 240:
            verbatim = verbatim[:237].rstrip() + "..."
        items.append(
            ChecklistItem(
                text=text,
                kind=slot,
                source="llm",
                label=slot,
                confirmed=True,
                verbatim=verbatim,
            )
        )
        accepted_audit.append(
            {
                "slot": slot,
                "kind": slot,
                "label": slot,
                "text": text,
                "verbatim": verbatim,
            }
        )
    return accepted_audit, items


def _evidence_span_is_denied(
    *,
    factor: str,
    evidence_span: str,
    message_normalized: str,
    intrinsically_negative_factors: frozenset[str] | None = None,
) -> bool:
    span = (evidence_span or "").strip()
    if not span or span.casefold() == "bare_reply" or not message_normalized:
        return False
    exempt = (
        intrinsically_negative_factors
        if intrinsically_negative_factors is not None
        else get_domain_pack().intrinsically_negative_factors
    )
    ctx, start, end = map_span_into_message(span, 0, len(span), message_normalized)
    if ctx == message_normalized and end > start:
        if polarity_for_span(ctx, start, end) == FACTOR_STATE_DENIED:
            return True
        if factor not in exempt:
            if polarity_for_span(span, 0, len(span)) == FACTOR_STATE_DENIED:
                return True
    elif factor not in exempt:
        if polarity_for_span(span, 0, len(span)) == FACTOR_STATE_DENIED:
            return True
    return False


def _apply_entailment_rules(
    factor_states: dict[str, str],
    valid_factors: set[str],
    entailment_rules: Sequence[EntailmentRule],
) -> dict[str, str]:
    """Apply declarative domain factor entailment rules (affirm forward, deny reverse)."""
    out = dict(factor_states)
    for rule in entailment_rules:
        if (
            rule.implied_factor in valid_factors
            and out.get(rule.source_factor) == FACTOR_STATE_AFFIRMED
        ):
            out[rule.implied_factor] = FACTOR_STATE_AFFIRMED
        if (
            rule.reverse_denial
            and rule.source_factor in valid_factors
            and out.get(rule.implied_factor) == FACTOR_STATE_DENIED
            and out.get(rule.source_factor) != FACTOR_STATE_AFFIRMED
        ):
            out[rule.source_factor] = FACTOR_STATE_DENIED
    return out


def _dedupe_merge_checklist(
    prior: Sequence[Mapping[str, Any]],
    new_items: list[ChecklistItem],
) -> list[dict[str, Any]]:
    """Merge via ``checklist.merge_checklist_items`` while avoiding cross-source text dupes."""
    base = ensure_checklist_ids([dict(row) for row in prior])
    existing_norm = {
        (
            str(r.get("text") or "").strip().casefold(),
            str(r.get("kind") or "").strip().casefold(),
            str(r.get("label") or "").strip().casefold(),
        )
        for r in base
    }
    filtered: list[ChecklistItem] = []
    for item in new_items:
        sig = (
            item.text.strip().casefold(),
            item.kind.strip().casefold(),
            item.label.strip().casefold(),
        )
        if sig in existing_norm:
            continue
        existing_norm.add(sig)
        filtered.append(item)
    return merge_checklist_items(base, filtered)


def analyze_and_ground_turn(
    state: Mapping[str, Any],
    *,
    ontology: RedFlagOntology,
    pack: DomainPack | None = None,
    model: Any = None,
) -> AnalyzeResult:
    """Run AMIE Step 1 (optional local hints + single LLM extract + Verification Gate)."""
    active_pack = pack if pack is not None else pack_from_state(state)
    system_instruction = active_pack.load_system_instruction()
    schema = build_analyze_schema(active_pack)
    message_normalized = _extract_user_message(state)
    suggested_spans, utterance_hints = collect_local_hints(message_normalized)

    messages = build_analyze_messages(
        state,
        ontology=ontology,
        message_normalized=message_normalized,
        pack=active_pack,
        suggested_spans=suggested_spans,
        utterance_hints=utterance_hints,
    )

    asked_factors = _asked_factors_from_state(state, ontology)
    asked_slots = _asked_slots_from_state(state)
    bare_polarity = _detect_bare_reply_polarity(message_normalized)

    usage_before = current_turn_usage()
    payload: dict[str, Any] | None = None
    last_raw = ""
    attempts = 0
    max_attempts = 2
    retry_reasons: list[str] = []

    while attempts < max_attempts:
        attempts += 1
        try:
            last_raw = call_llm_model(
                messages,
                schema=schema,
                model=model,
                generate_fn=generate_from_messages,
                unconfigured_error=lambda: AnalyzeFailedError(
                    "generator_not_configured", attempts=0
                ),
                max_new_tokens=ANALYZE_MAX_NEW_TOKENS,
                temperature=0.1,
                system_instruction=system_instruction,
            )
        except AnalyzeFailedError:
            raise
        except GenerationEmptyError as exc:
            if attempts < max_attempts:
                retry_reasons.append("generation_empty_or_truncated")
                _log.warning(
                    "amie_kg analyzer empty/truncated generation on attempt %d; retrying once: %s",
                    attempts,
                    exc,
                )
                messages = [
                    *messages,
                    {"role": "assistant", "content": "(truncated)"},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty or hit the output token limit. "
                            "Return ONLY one concise valid JSON object matching the required schema."
                        ),
                    },
                ]
                continue
            raise AnalyzeFailedError(
                f"analyze_llm_error: {exc}",
                raw_response=last_raw[:500],
                attempts=attempts,
                retry_reasons=retry_reasons,
            ) from exc
        except Exception as exc:
            _log.warning("amie_kg analyzer model call failed (attempt %d): %s", attempts, exc)
            raise AnalyzeFailedError(
                f"analyze_llm_error: {exc}",
                raw_response=last_raw[:500],
                attempts=attempts,
                retry_reasons=retry_reasons,
            ) from exc

        payload = _parse_analyze_payload(last_raw)
        if payload is not None:
            raw_chart = payload.get("chart_updates") or []
            raw_factors = payload.get("factor_updates") or []
            raw_q = str(payload.get("patient_question") or "").strip()
            if raw_q.casefold() in {"null", "none"}:
                raw_q = ""
            if (
                attempts < max_attempts
                and bool(message_normalized)
                and bare_polarity is None
                and not state.get("awaiting_closing_symptoms")
                and (bool(asked_factors or asked_slots) or len(message_normalized.split()) >= 4)
                and not raw_chart
                and not raw_factors
                and not raw_q
            ):
                retry_reasons.append("empty_extraction")
                targets: list[str] = []
                if asked_factors:
                    targets.append(f"KG factors: {', '.join(asked_factors)}")
                if asked_slots:
                    targets.append(f"HPI slots: {', '.join(asked_slots)}")
                if targets:
                    _log.warning(
                        "amie_kg analyzer empty extraction on active targets "
                        "(asked_factors=%r, asked_slots=%r) on attempt %d; retrying once",
                        asked_factors,
                        asked_slots,
                        attempts,
                    )
                    repair_prompt = (
                        "Your previous reply returned empty chart_updates and factor_updates even though "
                        f"the patient was asked about {'; '.join(targets)}. "
                        "Re-read LATEST PATIENT MESSAGE and extract all answered HPI slots into "
                        "chart_updates and all addressed KG factors into factor_updates "
                        '(emit state="denied" for negated findings and state="unknown" if unsure). '
                        "Return ONLY one valid JSON object matching the schema."
                    )
                else:
                    _log.warning(
                        "amie_kg analyzer empty extraction on substantive message "
                        "(words=%d) on attempt %d; retrying once",
                        len(message_normalized.split()),
                        attempts,
                    )
                    threshold_names = [f'"{r.factor}"' for r in active_pack.threshold_rules]
                    threshold_hint = (
                        f" (including {' and '.join(threshold_names)} when applicable)"
                        if threshold_names
                        else ""
                    )
                    repair_prompt = (
                        "Your previous reply returned empty chart_updates and factor_updates even though "
                        "the patient shared clinical details. "
                        "Re-read LATEST PATIENT MESSAGE and extract all stated HPI facts into "
                        "chart_updates and all clearly stated KG factors"
                        f"{threshold_hint} "
                        "into factor_updates "
                        '(emit state="denied" for negated findings and state="unknown" if unsure). '
                        "Return ONLY one valid JSON object matching the schema."
                    )
                messages = [
                    *messages,
                    {"role": "assistant", "content": (last_raw[:600] if last_raw else "(empty)")},
                    {"role": "user", "content": repair_prompt},
                ]
                continue
            break

        if attempts < max_attempts:
            retry_reasons.append("malformed_json")
            _log.info("amie_kg analyzer malformed JSON on attempt %d; retrying once", attempts)
            repair_prompt = (
                "Your previous reply was not a valid JSON object matching the required schema. "
                "Return ONLY a single valid JSON object with keys: "
                "thought, chart_updates, factor_updates, symptoms_changed, patient_question."
            )
            messages = [
                *messages,
                {"role": "assistant", "content": (last_raw[:600] if last_raw else "(empty)")},
                {"role": "user", "content": repair_prompt},
            ]

    usage_after = current_turn_usage()
    usage = _usage_delta(usage_before, usage_after)

    if payload is None:
        raise AnalyzeFailedError(
            "analyze_parse_failed: model did not return valid JSON after 1 retry",
            raw_response=last_raw[:500],
            attempts=attempts,
            retry_reasons=retry_reasons,
        )

    thought = str(payload.get("thought") or "").strip()
    symptoms_changed = payload.get("symptoms_changed") is True
    patient_question = str(payload.get("patient_question") or "").strip()
    if patient_question.casefold() in {"null", "none"}:
        patient_question = ""

    # 1. Normalize chart_updates first so threshold gating can inspect age/severity slots.
    accepted_chart_updates, new_checklist_items = _normalize_chart_updates(
        payload.get("chart_updates"),
        pack=active_pack,
    )

    # 2. Deterministic Verification Gate on factor_updates.
    valid_factors = ontology.factor_set()
    canonical_by_cf = {f.casefold(): f for f in ontology.all_factors}
    asked_factor_set = set(asked_factors)

    accepted_factors: list[dict[str, Any]] = []
    rejected_factors: list[dict[str, Any]] = []
    turn_factor_updates: dict[str, str] = {}

    raw_factor_updates = payload.get("factor_updates") or []
    for raw in raw_factor_updates:
        if not isinstance(raw, Mapping):
            rejected_factors.append({"raw": raw, "reason": "malformed_factor_update"})
            continue

        raw_name = str(raw.get("factor") or "").strip()
        proposed_state = str(raw.get("state") or "").strip().casefold()
        evidence_span = str(raw.get("evidence_span") or "").strip()

        if not raw_name or proposed_state not in VALID_FACTOR_POLARITIES:
            rejected_factors.append(
                {
                    "factor": raw_name,
                    "proposed_state": proposed_state,
                    "evidence_span": evidence_span,
                    "reason": "invalid_factor_or_state",
                }
            )
            continue

        # Gate 1: Ontology membership (case-insensitive canonical normalization).
        canon_factor = canonical_by_cf.get(raw_name.casefold())
        if canon_factor is None or canon_factor not in valid_factors:
            rejected_factors.append(
                {
                    "factor": raw_name,
                    "proposed_state": proposed_state,
                    "evidence_span": evidence_span,
                    "reason": "unknown_factor",
                }
            )
            continue

        resolved_state = proposed_state

        # Gate 2: Threshold gating driven by DomainPack.threshold_rules.
        threshold_factor_cfs = {r.factor.casefold() for r in active_pack.threshold_rules}
        if canon_factor.casefold() in threshold_factor_cfs:
            gate = passes_threshold_gate(
                canon_factor,
                message_normalized,
                accepted_chart_updates,
                pack=active_pack,
            )
            is_direct_bare_answer = (
                bare_polarity is not None and canon_factor in asked_factor_set
            )
            if resolved_state == FACTOR_STATE_AFFIRMED:
                if gate == FACTOR_STATE_AFFIRMED:
                    pass
                elif gate == FACTOR_STATE_DENIED:
                    resolved_state = FACTOR_STATE_DENIED
                    rejected_factors.append(
                        {
                            "factor": canon_factor,
                            "proposed_state": proposed_state,
                            "resolved_state": resolved_state,
                            "evidence_span": evidence_span,
                            "reason": "threshold_gate_override_to_denied",
                        }
                    )
                elif is_direct_bare_answer and bare_polarity == FACTOR_STATE_AFFIRMED:
                    pass
                else:
                    rejected_factors.append(
                        {
                            "factor": canon_factor,
                            "proposed_state": proposed_state,
                            "evidence_span": evidence_span,
                            "reason": "threshold_gate_failed",
                        }
                    )
                    continue
            elif resolved_state == FACTOR_STATE_DENIED:
                if gate == FACTOR_STATE_AFFIRMED:
                    rejected_factors.append(
                        {
                            "factor": canon_factor,
                            "proposed_state": proposed_state,
                            "evidence_span": evidence_span,
                            "reason": "threshold_gate_contradicts_denial",
                        }
                    )
                    continue

        # Gate 3a: Polarity verification for affirmed spans via factor_polarity.
        if resolved_state == FACTOR_STATE_AFFIRMED and _evidence_span_is_denied(
            factor=canon_factor,
            evidence_span=evidence_span,
            message_normalized=message_normalized,
            intrinsically_negative_factors=active_pack.intrinsically_negative_factors,
        ):
            rejected_factors.append(
                {
                    "factor": canon_factor,
                    "proposed_state": proposed_state,
                    "evidence_span": evidence_span,
                    "reason": "negated_evidence_span",
                }
            )
            continue

        turn_factor_updates[canon_factor] = resolved_state
        accepted_factors.append(
            {
                "factor": canon_factor,
                "state": resolved_state,
                "evidence_span": evidence_span,
                "source": "llm",
            }
        )

    # Gate 3b: Bare yes/no/unsure verification for asked_factors.
    if bare_polarity is not None and asked_factors:
        for factor in asked_factors:
            current = turn_factor_updates.get(factor)
            if current is None:
                turn_factor_updates[factor] = bare_polarity
                accepted_factors.append(
                    {
                        "factor": factor,
                        "state": bare_polarity,
                        "evidence_span": "bare_reply",
                        "source": "bare_reply_backfill",
                    }
                )
            elif current != bare_polarity:
                rejected_factors.append(
                    {
                        "factor": factor,
                        "proposed_state": current,
                        "resolved_state": bare_polarity,
                        "evidence_span": "bare_reply",
                        "reason": "bare_reply_override",
                    }
                )
                turn_factor_updates[factor] = bare_polarity
                for entry in accepted_factors:
                    if entry["factor"] == factor:
                        entry["state"] = bare_polarity
                        entry["source"] = "bare_reply_override"

    # 4. Clean state merge.
    merged_checklist = _dedupe_merge_checklist(
        state.get("clinical_checklist") or (),
        new_checklist_items,
    )

    merged_factor_states = normalize_factor_states(
        state.get("factor_states"),
        canonical_by_cf=canonical_by_cf,
    )
    for factor, new_state in turn_factor_updates.items():
        if new_state == FACTOR_STATE_UNKNOWN:
            # Never silently erase a previously confirmed affirmed/denied factor.
            merged_factor_states.setdefault(factor, FACTOR_STATE_UNKNOWN)
        else:
            merged_factor_states[factor] = new_state

    merged_factor_states = _apply_entailment_rules(
        merged_factor_states,
        valid_factors,
        active_pack.entailment_rules,
    )
    matched_factors = sorted(
        f for f, s in merged_factor_states.items() if s == FACTOR_STATE_AFFIRMED
    )

    extraction_entry: dict[str, Any] = {
        "source": "amie_kg_analyzer",
        "user_message": message_normalized,
        "thought": thought,
        "chart_updates": accepted_chart_updates,
        "accepted_factors": accepted_factors,
        "rejected_factors": rejected_factors,
        "symptoms_changed": symptoms_changed,
        "patient_question": patient_question,
        "llm_attempts": attempts,
        "retried": attempts > 1,
    }
    if retry_reasons:
        extraction_entry["retry_reasons"] = list(retry_reasons)
    if suggested_spans:
        extraction_entry["suggested_spans"] = list(suggested_spans)
    if utterance_hints:
        extraction_entry["utterance_hints"] = dict(utterance_hints)
    if usage is not None:
        extraction_entry["usage"] = dict(usage)

    return AnalyzeResult(
        thought=thought,
        clinical_checklist=merged_checklist,
        factor_states=merged_factor_states,
        matched_factors=matched_factors,
        symptoms_changed=symptoms_changed,
        patient_question=patient_question,
        suggested_spans=suggested_spans,
        utterance_hints=utterance_hints,
        extraction_entry=extraction_entry,
        usage=usage,
    )


__all__ = [
    "ANALYZE_MAX_NEW_TOKENS",
    "ANALYZE_SCHEMA",
    "AnalyzeFailedError",
    "AnalyzeResult",
    "analyze_and_ground_turn",
    "build_analyze_messages",
    "build_analyze_schema",
    "collect_local_hints",
    "passes_threshold_gate",
]
