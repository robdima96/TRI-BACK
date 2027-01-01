"""Hard-risk safety catalog and policy gate (:data:`RISK_CATALOG`, :func:`apply_policy`).

Architectural invariants:
- ``RISK_CATALOG`` is intentionally restricted to immediately life-threatening general
  emergencies (``suicide_self_harm``, ``chest_pain``, ``respiratory_distress``).
  Musculoskeletal red-flag syndromes (``CES``, ``AAA``, ``DVT``, fracture, infection,
  malignancy) are reasoned over by the AMIE clinical knowledge-graph/Bayesian pipeline.
- Every catalog term is precompiled with word boundaries and gated by span polarity
  (:func:`polarity_for_span` ``!= "denied"``) so routine screening denials such as
  ``"lower back pain, no chest pain or shortness of breath"`` never trigger false
  emergency escalations.
- ``escalated=True`` is reserved strictly for ``RISK_CATALOG`` hits (driving the study
  UI emergency banner and locking ``session_phase`` to ``dormant``).
"""

from __future__ import annotations

import re

from app.schemas import ClinicalChecklist
from app.services.rag.factor_polarity import (
    FACTOR_STATE_DENIED,
    map_span_into_message,
    polarity_for_span,
)

# Hard escalate is limited to immediately life-threatening presentations.
# Low-back red-flag clusters (CES / AAA / DVT / fracture / infection /
# malignancy) are evaluated by the disposition model from factor clusters,
# the clinical-reasoning framework, and the high-acuity priority list — not
# by this catalog.

# Catalog id -> trigger substrings (lowercase, normalized for matching)
RISK_CATALOG: dict[str, frozenset[str]] = {
    "suicide_self_harm": frozenset(
        {
            "suicide",
            "self-harm",
            "self harm",
            "kill myself",
            "end it all"
        }
    ),
    "chest_pain": frozenset({"chest pain"}),
    "respiratory_distress": frozenset(
        {
            "cannot breathe",
            "can not breathe",
            "can't breathe",
            "trouble breathing",
            "shortness of breath",
            "breathlessness",
            "gasping for breath",
            "panting",
        }
    ),
}


# processing
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    s = s.casefold().strip()
    s = _WS.sub(" ", s)
    return s


def _compile_risk_term(term: str) -> re.Pattern[str]:
    norm_term = _norm(term)
    escaped = re.escape(norm_term)
    prefix = r"\b" if norm_term and re.match(r"\w", norm_term[0]) else ""
    suffix = r"\b" if norm_term and re.match(r"\w", norm_term[-1]) else ""
    return re.compile(rf"{prefix}{escaped}{suffix}", re.IGNORECASE)


_RISK_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    rid: tuple((term, _compile_risk_term(term)) for term in sorted(terms))
    for rid, terms in RISK_CATALOG.items()
}


def _has_non_denied_risk_match(
    text: str,
    pattern: re.Pattern[str],
    *,
    source_message: str | None = None,
) -> bool:
    """True when ``pattern`` hits a span that is not explicitly negated.

    Invariant: uses ``!= FACTOR_STATE_DENIED`` (rather than ``== AFFIRMED``) so hedged
    or uncertain emergency mentions ("not sure if I'm having chest pain") still escalate
    conservatively while clear denials ("no chest pain") pass through.
    """
    for match in pattern.finditer(text):
        if source_message:
            ctx, s, e = map_span_into_message(
                text, match.start(), match.end(), source_message
            )
        else:
            ctx, s, e = text, match.start(), match.end()
        if polarity_for_span(ctx, s, e) != FACTOR_STATE_DENIED:
            return True
    return False


# risk detection in message_normalized AND checklist.items
def hits_for_clinical_path(
    checklist: ClinicalChecklist, message_normalized: str
) -> list[str]:
    hits: set[str] = set()
    msg_norm = _norm(message_normalized or "")
    item_norms = [_norm(it.text) for it in checklist.items if it.text and _norm(it.text)]

    for rid, compiled_terms in _RISK_PATTERNS.items():
        matched = False
        if msg_norm:
            for _term, pat in compiled_terms:
                if _has_non_denied_risk_match(msg_norm, pat):
                    hits.add(rid)
                    matched = True
                    break
        if matched:
            continue
        for item_text in item_norms:
            for _term, pat in compiled_terms:
                if _has_non_denied_risk_match(
                    item_text, pat, source_message=msg_norm or None
                ):
                    hits.add(rid)
                    matched = True
                    break
            if matched:
                break
    return sorted(hits)

# policy enforcement
# maps to three ChatState fields set in policy_gate_node():
# state["escalated"] = escalated
# state["safety_reason"] = reason
# state["final_response"] = final_response
def apply_policy(
    draft_response: str,
    risk_hits: list[str],
    *,
    generator_failed: bool = False,
) -> tuple[bool, str | None, str]:
    from app.services.generator import (
        GENERATOR_SYSTEM_FAILURE_REASON,
        GENERATOR_SYSTEM_FAILURE_TEXT,
        is_generator_system_failure,
    )

    # risk escalation- overrides draft LLM response
    if risk_hits:
        reason = (
            f"Risk pattern matched: {', '.join(risk_hits)}; "
            "escalate to human or emergency care per protocol."
        )
        response = (
            "Your symptoms may need urgent in-person or emergency care. If this is a "
            "medical emergency, go to the nearest emergency department (ER) or call "
            "emergency services now."
        )
        return True, reason, response

    # Generator/backend failure must never look like a clinical ED disposition.
    # escalated is reserved for RISK_CATALOG hits; the study banner keys off it.
    if generator_failed or is_generator_system_failure(draft_response):
        return False, GENERATOR_SYSTEM_FAILURE_REASON, GENERATOR_SYSTEM_FAILURE_TEXT

    return False, None, draft_response
