"""Post-disposition dormant phase: canned replies until symptoms change."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from app.domains import get_domain_pack
from app.orchestrator.checklist import checklist_row_key
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    polarity_for_span,
)
from app.session_enrichment import new_items_added

if TYPE_CHECKING:
    from app.domains.base import DomainPack

INTAKE_PHASE = "intake"
DORMANT_PHASE = "dormant"

DORMANT_REPLY = (
    "I was built to help you navigate the healthcare system - I cannot provide a medical diagnosis. "
    "If your symptoms have changed, please let me know in the chat."
)

# Whole-message empty / unsure / bare-no replies.
_EMPTY_ANSWER = re.compile(
    r"^\s*(?:i\s+don'?t\s+know|idk|unsure|not\s+sure|n/?a|nothing|none|"
    r"no\s+idea|\?+|no|nope|nah)\s*[.!]*\s*$",
    re.I,
)

# Short non-symptom acknowledgements / closing refusals that must NOT reopen
# a dormant session or clear awaiting_closing_symptoms.
_NO_CHANGE_REPLY = re.compile(
    r"^\s*(?:"
    r"(?:no[,.\s]+)?nothing\s+(?:else|new|changed|to\s+add)|"
    r"no\s+(?:new|other|additional)?\s*(?:symptoms?|changes?)|"
    r"that'?s\s+(?:all|it|everything)|"
    r"all\s+(?:good|set)|"
    r"(?:no\s+)?thanks?(?:\s+you)?|"
    r"ok(?:ay)?|got\s+it|understood|sounds\s+good|"
    r"bye|goodbye"
    r")\s*[.!]*\s*$",
    re.I,
)

# Bounded pure-denial closing confirmations (whole-message anchored so any
# extra clause, new symptom, or history disclosure is rejected).
_CLOSING_CONFIRMATION_REPLY = re.compile(
    r"^\s*(?:(?:no|nope|nah)[,.\s]+)?"
    r"(?:"
    r"i\s+(?:don'?t|do\s+not)\s+(?:have|think\s+of)\s+(?:anything\s+else|any\s+(?:other|new|additional|more)\s+symptoms?)"
    r"(?:\s+to\s+(?:add|mention|share|report))?"
    r"|i\s+(?:haven'?t|have\s+not)\s+(?:noticed|had|experienced)\s+(?:anything\s+else|any\s+(?:other|new|additional|more)\s+symptoms?)"
    r"|i\s+(?:can'?t|cannot)\s+think\s+of\s+anything\s+else"
    r"|not\s+that\s+i\s+can\s+think\s+of"
    r"|i\s+(?:don'?t|do\s+not)\s+think\s+so"
    r"|(?:i\s+think\s+)?i(?:'ve|\s+have)\s+(?:mentioned|shared|told\s+you|covered)\s+(?:everything|it\s+all)"
    r"|that'?s\s+(?:all|it|everything)(?:\s+i\s+(?:have|can\s+think\s+of))?"
    r"|nothing\s+(?:else|new|more|additional)(?:\s+(?:to\s+(?:add|mention|share|report)|comes\s+to\s+mind|i\s+can\s+think\s+of))?"
    r")"
    r"(?:[,.\s]+(?:thanks?|thank\s+you))?"
    r"\s*[.!]*\s*$",
    re.I,
)

_SYMPTOM_KINDS = frozenset(
    {
        "symptom",
        "symptom_quality",
        "symptom_severity",
        "symptom_duration",
        "provocative",
        "palliative",
        "trigger",
    }
)
_SYMPTOM_LABELS = frozenset(
    {
        "symptom",
        "body part",
        "symptom quality",
        "symptom severity",
        "symptom duration",
        "symptom provocative factor",
        "symptom palliative factor",
        "sign",
    }
)

# Affirmative / worsening language after the canned "have your symptoms changed?"
_CHANGE_AFFIRM = re.compile(
    r"(?:"
    r"^\s*(?:yes|yeah|yep|yup)\s*[.!]?\s*$"
    r"|it'?s\s+worse|they(?:'ve|\s+have)\s+changed|the\s+pain\s+is\s+worse"
    r"|getting\s+worse|worsen(?:ed|ing)|more\s+severe"
    r"|now\s+my\s+|going\s+down\s+my\s+|spread(?:ing)?\s+to\s+my\s+"
    r"|new\s+symptom"
    r")",
    re.I,
)


@lru_cache(maxsize=16)
def _compiled_symptom_change_re(cues: tuple[str, ...]) -> re.Pattern[str] | None:
    if not cues:
        return None
    return re.compile(r"\b(?:" + "|".join(cues) + r")\b", re.I)


def is_empty_slot_answer(text: str) -> bool:
    """True when ``text`` is a whole-message empty / unsure / bare-no reply."""
    return bool(_EMPTY_ANSWER.match(text or ""))


def is_closing_confirmation_reply(message: str) -> bool:
    """True only for explicit, content-free denials/confirmations to the closing prompt."""
    text = (message or "").strip()
    if not text or _CHANGE_AFFIRM.search(text):
        return False
    return bool(
        _EMPTY_ANSWER.match(text)
        or _NO_CHANGE_REPLY.match(text)
        or _CLOSING_CONFIRMATION_REPLY.match(text)
    )


def _is_symptom_row(row: dict[str, Any]) -> bool:
    if str(row.get("kind") or "").casefold() in _SYMPTOM_KINDS:
        return True
    return str(row.get("label") or "").casefold() in _SYMPTOM_LABELS


def detect_symptom_change(
    *,
    message: str,
    prior_checklist: list[dict[str, Any]] | None = None,
    merged_checklist: list[dict[str, Any]] | None = None,
    pack: DomainPack | None = None,
) -> bool:
    """True when this turn adds/modifies symptom rows or reports new/changed symptoms."""
    text = (message or "").strip()
    if _CHANGE_AFFIRM.search(text):
        return True
    if is_empty_slot_answer(text) or _NO_CHANGE_REPLY.match(text):
        return False
    prior = prior_checklist or []
    merged = merged_checklist or []
    prior_keys = {checklist_row_key(r) for r in prior if _is_symptom_row(r)}
    for row in merged:
        if not _is_symptom_row(row):
            continue
        if checklist_row_key(row) not in prior_keys:
            return True
    active_pack = pack if pack is not None else get_domain_pack()
    cue_re = _compiled_symptom_change_re(tuple(active_pack.symptom_change_cues))
    if cue_re is not None:
        for m in cue_re.finditer(text):
            if polarity_for_span(text, m.start(), m.end()) != FACTOR_STATE_DENIED:
                return True
    return False


def _row_confirmed_not_false(row: Mapping[str, Any]) -> bool:
    if "confirmed" not in row:
        return True
    value = row.get("confirmed")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() not in {"false", "0", "no"}
    return bool(value)


def _span_is_denied(span: str) -> bool:
    text = (span or "").strip()
    if not text:
        return False
    return polarity_for_span(text, 0, len(text)) == FACTOR_STATE_DENIED


def _chart_row_is_non_negated(row: Mapping[str, Any]) -> bool:
    if not _row_confirmed_not_false(row):
        return False
    text = str(row.get("text") or "").strip()
    verbatim = str(row.get("verbatim") or "").strip()
    if not text and not verbatim:
        return False
    if _span_is_denied(text) or _span_is_denied(verbatim):
        return False
    return True


def red_flag_scoring_factors(
    ontology: Any,
    *,
    default_condition: str,
) -> frozenset[str]:
    """Scoring factors for every non-default condition (red-flag neighbourhoods)."""
    default_cf = (default_condition or "").strip().casefold()
    names: set[str] = set()
    for cond in getattr(ontology, "conditions", ()) or ():
        if str(cond or "").strip().casefold() == default_cf:
            continue
        for factor in ontology.scoring_factors_for(cond):
            cleaned = str(factor or "").strip()
            if cleaned:
                names.add(cleaned)
    return frozenset(names)


def detect_grounded_change(
    *,
    prior_checklist: Sequence[Mapping[str, Any]] | None = None,
    merged_checklist: Sequence[Mapping[str, Any]] | None = None,
    prior_factor_states: Mapping[str, str] | None = None,
    merged_factor_states: Mapping[str, str] | None = None,
    red_flag_factors: Collection[str] = (),
) -> bool:
    """True when Step 1 grounded a new non-negated chart fact or affirmed red-flag factor.

    Unlike ``detect_symptom_change``, this inspects the post-analyze checklist,
    including ``other`` rows, and newly affirmed red-flag factor states.
    """
    prior_rows = [dict(row) for row in (prior_checklist or ())]
    merged_rows = [dict(row) for row in (merged_checklist or ())]
    for row in new_items_added(prior_rows, merged_rows):
        if _chart_row_is_non_negated(row):
            return True

    red_flag_cf = {str(name).strip().casefold() for name in red_flag_factors if str(name).strip()}
    prior_states = {
        str(name).strip().casefold(): str(state or "").strip().casefold()
        for name, state in (prior_factor_states or {}).items()
        if str(name).strip()
    }
    for raw_name, raw_state in (merged_factor_states or {}).items():
        name = str(raw_name or "").strip()
        if not name or name.casefold() not in red_flag_cf:
            continue
        if str(raw_state or "").strip().casefold() != FACTOR_STATE_AFFIRMED:
            continue
        if prior_states.get(name.casefold()) != FACTOR_STATE_AFFIRMED:
            return True
    return False


def is_dormant_phase(state: dict[str, Any]) -> bool:
    return (state.get("session_phase") or INTAKE_PHASE) == DORMANT_PHASE
