"""Post-disposition dormant phase: canned replies until symptoms change."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from app.domains import get_domain_pack
from app.orchestrator.checklist import checklist_row_key
from app.services.rag.factor_polarity import FACTOR_STATE_DENIED, polarity_for_span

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

_SYMPTOM_KINDS = frozenset(
    {
        "symptom",
        "symptom_quality",
        "symptom_severity",
        "symptom_duration",
        "provocative",
        "palliative",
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


def is_dormant_phase(state: dict[str, Any]) -> bool:
    return (state.get("session_phase") or INTAKE_PHASE) == DORMANT_PHASE
