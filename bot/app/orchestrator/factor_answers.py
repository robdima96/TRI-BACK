"""Credit the reply to a graph factor question into ``factor_states``.

A bare "no" is a denial here. The same string is a non-answer to a slot
question (``slot_answers._EMPTY_ANSWER``) and must not reach
``credit_asked_slot_answer``.
"""

from __future__ import annotations

import re
from typing import Iterable

from app.services.agentic_graph_rag.ontology import (
    FactorQuestionSpec,
    get_factor_question_spec,
)
from app.services.graphrag.schemas import FactorMatch
from app.services.rag.factor_matcher import apply_neuro_entailment
from app.services.rag.factor_patterns import (
    _severity_implies_not_severe,
    _severity_implies_severe,
)
from app.services.rag.factor_polarity import (
    ASKED_FACTOR_NOT_ANSWERED,
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
    FactorPolarity,
    _word_bounded_pattern,
    polarity_for_span,
)

_UNCERTAINTY = re.compile(
    r"^\s*(?:i\s+don'?t\s+know|idk|unsure|not\s+sure|n/?a|"
    r"no\s+idea|not\s+certain|\?+)\s*[.!]*\s*$",
    re.I,
)
_BARE_YES = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|yea|y|i have|i did|i do|"
    r"a little|a bit|sometimes|i think so)\b",
    re.I,
)
_BARE_NO = re.compile(
    r"^\s*(?:no|nope|nah|n|not really|i haven'?t|i don'?t|never|none)\b",
    re.I,
)

COMORBIDITY_PROMPT_FACTORS: tuple[str, ...] = (
    "Diabetes",
    "Osteoarthritis",
    "Rheumatoid arthritis",
)


def _synonym_span(message: str, spec: FactorQuestionSpec) -> tuple[int, int] | None:
    if not message:
        return None
    needles = (spec.factor, *spec.synonyms)
    polarity_rank = {
        FACTOR_STATE_AFFIRMED: 2,
        FACTOR_STATE_DENIED: 1,
        FACTOR_STATE_UNKNOWN: 0,
    }
    best_span: tuple[int, int] | None = None
    best_key: tuple[int, int, int] | None = None
    seen_spans: set[tuple[int, int]] = set()
    for needle in needles:
        n = needle.strip()
        if not n:
            continue
        pat = _word_bounded_pattern(n)
        for m in pat.finditer(message):
            span = (m.start(), m.end())
            if span in seen_spans or span[1] <= span[0]:
                continue
            seen_spans.add(span)
            pol = polarity_for_span(message, span[0], span[1])
            key = (polarity_rank.get(pol, 0), span[1] - span[0], span[0])
            if best_key is None or key > best_key:
                best_key = key
                best_span = span
    return best_span


def polarity_for_factor_reply(
    message: str,
    spec: FactorQuestionSpec,
) -> FactorPolarity:
    """Interpret the patient's reply relative to the factor just asked."""
    text = (message or "").strip()
    if not text:
        return FACTOR_STATE_UNKNOWN
    if _UNCERTAINTY.match(text):
        return FACTOR_STATE_UNKNOWN
    if spec.factor == "Severe pain":
        if _severity_implies_severe(text):
            return FACTOR_STATE_AFFIRMED
        if _severity_implies_not_severe(text):
            return FACTOR_STATE_DENIED
    span = _synonym_span(text, spec)
    if span is not None:
        return polarity_for_span(text, span[0], span[1])
    if _BARE_NO.match(text):
        return FACTOR_STATE_DENIED
    if _BARE_YES.match(text):
        return FACTOR_STATE_AFFIRMED
    return FACTOR_STATE_UNKNOWN


def credit_asked_factor_answer(
    *,
    message: str,
    asked_factor: str | None,
    factor_states: dict[str, str] | None,
) -> dict[str, str]:
    """Write affirmed|denied|unknown for ``asked_factor`` from this turn's reply.

    Does not add checklist rows (a "no" must not become matchable text).
    Overwrites this factor's prior state so a bare yes/no wins over matcher noise.
    """
    out = dict(factor_states or {})
    if not asked_factor:
        return apply_neuro_entailment(out)
    spec = get_factor_question_spec(asked_factor)
    if spec is None or not spec.askable:
        return apply_neuro_entailment(out)
    polarity = polarity_for_factor_reply(message, spec)
    if polarity == FACTOR_STATE_UNKNOWN:
        # Don't clear a sticky affirmed/denied with "not sure".
        out.setdefault(asked_factor, FACTOR_STATE_UNKNOWN)
    else:
        out[asked_factor] = polarity
    return apply_neuro_entailment(out)


def apply_asked_factor_reply(
    *,
    asked_factor: str | None,
    reply: str | None,
    factor_states: dict[str, str] | None,
) -> dict[str, str]:
    """Apply the enricher's asked_factor_reply without a heuristic overwrite."""
    out = dict(factor_states or {})
    if not asked_factor:
        return apply_neuro_entailment(out)
    value = (reply or "").strip().casefold()
    if not value or value == ASKED_FACTOR_NOT_ANSWERED:
        return apply_neuro_entailment(out)
    if value == FACTOR_STATE_UNKNOWN:
        out.setdefault(asked_factor, FACTOR_STATE_UNKNOWN)
        return apply_neuro_entailment(out)
    if value in {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED}:
        out[asked_factor] = value
    return apply_neuro_entailment(out)


def credit_comorbidity_denial(
    factor_states: dict[str, str] | None,
) -> dict[str, str]:
    """Record denied for chronic conditions explicitly named in the comorbidities prompt."""
    out = dict(factor_states or {})
    for factor in COMORBIDITY_PROMPT_FACTORS:
        if factor not in out:
            out[factor] = FACTOR_STATE_DENIED
    return out


def credit_asked_factor_bundle(
    *,
    message: str,
    asked_factors: Iterable[str] | None,
    llm_ran: bool = False,
    turn_matches: Iterable[FactorMatch] | None = None,
    enricher_affirmed: Iterable[str] | None = None,
    factor_states: dict[str, str] | None = None,
) -> dict[str, str]:
    """Resolve a multi-factor condition bundle: affirmed options stay affirmed; all others become denied.

    When the enricher LLM ran, ``enricher_affirmed`` (plus any positive checklist
    factor matches) is authoritative; deterministic span matching is only used as
    an offline fallback when no LLM is configured.
    """
    out = dict(factor_states or {})
    bundle: list[str] = []
    for raw in asked_factors or ():
        spec = get_factor_question_spec(str(raw or "").strip())
        if spec is not None and spec.askable and spec.factor not in bundle:
            bundle.append(spec.factor)
    if not bundle:
        return apply_neuro_entailment(out)

    bundle_set = set(bundle)
    affirmed: set[str] = set()
    denied_by_matcher: set[str] = set()
    for match in turn_matches or ():
        if match.factor_name in bundle_set:
            if match.polarity == FACTOR_STATE_AFFIRMED:
                affirmed.add(match.factor_name)
            elif match.polarity == FACTOR_STATE_DENIED:
                denied_by_matcher.add(match.factor_name)

    if llm_ran:
        for raw in enricher_affirmed or ():
            spec = get_factor_question_spec(str(raw or "").strip())
            if spec is not None and spec.factor in bundle_set and spec.factor not in denied_by_matcher:
                affirmed.add(spec.factor)
    else:
        text = (message or "").strip()
        for factor in bundle:
            spec = get_factor_question_spec(factor)
            if spec is None:
                continue
            span = _synonym_span(text, spec)
            if span is not None and polarity_for_span(text, span[0], span[1]) == FACTOR_STATE_AFFIRMED:
                affirmed.add(factor)

    for factor in bundle:
        if out.get(factor) == FACTOR_STATE_AFFIRMED:
            continue
        out[factor] = FACTOR_STATE_AFFIRMED if factor in affirmed else FACTOR_STATE_DENIED
    return apply_neuro_entailment(out)
