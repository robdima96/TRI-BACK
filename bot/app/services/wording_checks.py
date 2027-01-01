"""Deterministic patient-wording, acuity, and provenance checks.

Single phrase-validation gate for all patient-visible surfaces in TRI-BACK:
- Abbreviation-safe sentence splitting (:func:`split_sentences`) shared with
  :mod:`app.services.utterance_spans`.
- Sentence-local negation-aware phrase checks (:func:`phrase_is_affirmative`),
  ensuring e.g. ``"don't rely on self-care"`` satisfies no-self-care rules.
- Whole-token clinical abbreviation and jargon bans driven by the active
  :class:`~app.domains.base.DomainPack` (``knowledge graph``, ``ontology``;
  ``CES`` and ``ER``/``ED`` bounded so ordinary words like ``process`` never false-match)
  and probability/percent bans.
- Triage-acuity level obligations (:func:`advice_failures`) for ``routine_care``,
  ``urgent_care`` (same-day / today), and ``emergency_care`` (now / immediately /
  right away), isolating main recommendations from conditional safety-net clauses
  (:func:`_main_recommendation`).
- Ontology provenance grounding (:func:`intake_provenance_failures`,
  :func:`_ungrounded_labels`) enforcing ``observed`` vs. ``denied`` vs. ``explored``
  factor semantics, keyed per domain pack / ontology.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING

from app.schemas import ALLOWED_DISPOSITION_ACTIONS

if TYPE_CHECKING:
    from app.domains.base import DomainPack
    from app.services.graphrag.ontology import RedFlagOntology

_SENTINEL_DOT = "\x00"
_ABBREV_MULTI_DOT_RE = re.compile(r"\b(?:e\.g|i\.e|a\.m|p\.m)\.", re.I)
_ABBREV_SINGLE_DOT_RE = re.compile(
    r"\b(?:dr|mr|mrs|ms|prof|sr|jr|vs|mod|approx)\.", re.I
)
_ETC_MID_SENTENCE_RE = re.compile(r"\b[eE][tT][cC]\.(?!\s+[A-Z])")
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_ELLIPSIS_RE = re.compile(r"\.{2,}")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]+['\")\]]*(?:\s+|(?=[A-Z]))")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|don't|don’t|do not|cannot|can't|can’t|without)\b",
    re.I,
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:,|;|:|"
    r"\bbut\b|\bhowever\b|\balthough\b|\bthough\b|"
    r"\bexcept\b|\bwhereas\b|\bwhile\b|\byet\b|"
    r"\bactually\b|\binstead\b)",
    re.I,
)

_ABBREV_RE: dict[str, re.Pattern[str]] = {
    "ER": re.compile(r"\bER\b", re.I),
    "ED": re.compile(r"\bED\b", re.I),
}

_HARD_RISK_EMERGENCY = (
    "emergency department",
    "emergency room",
    "emergency services",
)
_TIME_NOW = ("now", "immediately", "immediate", "right away", "without delay")
_SELF_CARE = ("self-care", "manage at home")


def _default_pack() -> DomainPack:
    from app.domains import get_domain_pack

    return get_domain_pack()


def _resolve_banned_abbreviations(
    banned_abbreviations: Iterable[str] | Mapping[str, str] | None = None,
    pack: DomainPack | None = None,
) -> tuple[str, ...]:
    if banned_abbreviations is not None:
        raw = (
            banned_abbreviations.keys()
            if isinstance(banned_abbreviations, Mapping)
            else banned_abbreviations
        )
        return tuple(str(tok).strip() for tok in raw if str(tok).strip())
    active = pack if pack is not None else _default_pack()
    return tuple(str(tok).strip() for tok in active.banned_abbreviations if str(tok).strip())


@lru_cache(maxsize=64)
def _compiled_token_re(token: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(token)}\b", re.I)


def contains_whole_token(text: str, token: str) -> bool:
    """True when ``token`` is a whole word. ``CES`` does not match inside ``process``."""
    pattern = _ABBREV_RE.get(token.upper()) or _compiled_token_re(token)
    return pattern.search(text or "") is not None


def has_banned_abbreviation(
    text: str,
    *,
    banned_abbreviations: Iterable[str] | Mapping[str, str] | None = None,
    pack: DomainPack | None = None,
) -> bool:
    """Domain-banned clinical abbreviations as whole tokens. Not negation-aware."""
    blob = text or ""
    tokens = _resolve_banned_abbreviations(banned_abbreviations, pack)
    return any(contains_whole_token(blob, token) for token in tokens)


def _clause_prefix(sentence: str, start: int) -> str:
    prefix = sentence[: max(0, start)]
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(prefix))
    if boundaries:
        return prefix[boundaries[-1].end() :]
    return prefix


def phrase_is_affirmative(text: str, phrase: str) -> bool:
    """True when ``phrase`` occurs in a clause with no negation before that hit."""
    pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.I)
    for sentence in _sentences(text):
        for match in pattern.finditer(sentence):
            if _NEGATION_RE.search(_clause_prefix(sentence, match.start())) is None:
                return True
    return False


def question_recommends_care(
    text: str,
    *,
    pack: DomainPack | None = None,
) -> bool:
    """True when a question reply affirmatively recommends emergency, routine, or self-care."""
    if has_banned_abbreviation(text, pack=pack):
        return True
    emergency = any(phrase_is_affirmative(text, phrase) for phrase in _HARD_RISK_EMERGENCY) or any(
        contains_whole_token(text, token) and _token_is_affirmative(text, token)
        for token in ("ER", "ED")
    )
    lower = any(phrase_is_affirmative(text, phrase) for phrase in ("routine care", *_SELF_CARE))
    return emergency or lower


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking common clinical or prose abbreviations."""
    raw = (text or "").strip()
    if not raw:
        return []
    masked = _ELLIPSIS_RE.sub(lambda m: _SENTINEL_DOT * len(m.group(0)), raw)
    masked = _DECIMAL_DOT_RE.sub(_SENTINEL_DOT, masked)
    masked = _ABBREV_MULTI_DOT_RE.sub(
        lambda m: m.group(0).replace(".", _SENTINEL_DOT), masked
    )
    masked = _ABBREV_SINGLE_DOT_RE.sub(
        lambda m: m.group(0).replace(".", _SENTINEL_DOT), masked
    )
    masked = _ETC_MID_SENTENCE_RE.sub(
        lambda m: m.group(0).replace(".", _SENTINEL_DOT), masked
    )
    parts: list[str] = []
    cursor = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(masked):
        end_punct = match.start() + len(match.group(0).rstrip())
        chunk = masked[cursor:end_punct].replace(_SENTINEL_DOT, ".").strip()
        if chunk:
            parts.append(chunk)
        cursor = match.end()
    tail = masked[cursor:].replace(_SENTINEL_DOT, ".").strip()
    if tail:
        parts.append(tail)
    return parts


def _sentences(text: str) -> list[str]:
    return split_sentences(text)


def _token_is_affirmative(text: str, token: str) -> bool:
    pattern = _ABBREV_RE.get(token.upper()) or _compiled_token_re(token)
    for sentence in _sentences(text):
        for match in pattern.finditer(sentence):
            if _NEGATION_RE.search(_clause_prefix(sentence, match.start())) is None:
                return True
    return False


_JARGON_RE = re.compile(r"\bknowledge graph\b|\bontology\b", re.I)
_PROBABILITY_RE = re.compile(
    r"\d\s*%|\d\s*percent\b|\b(?:probability|posterior|likelihood)\b",
    re.I,
)
_SAFETY_NET_RE = re.compile(r"(?<!\beven\s)\b(?:if|unless|should you|in case)\b", re.I)
_LEADING_CONDITIONAL_RE = re.compile(
    r"^\s*(?:(?:and|or|but|however)\s+)?(?P<kw>if|unless|should you|in case)\b",
    re.I,
)

_FALLBACK_SAFETY_NET_CUES: tuple[str, ...] = (
    r"worse",
    r"worsen\w*",
    r"escalat\w*",
    r"develop\w*",
    r"become\w*",
    r"start\w*\s+to",
    r"new\b",
    r"sudden\w*",
    r"change\w*",
    r"spread\w*",
    r"progress\w*",
    r"improv\w*",
    r"settl\w*",
    r"resolv\w*",
    r"emergency",
)


@lru_cache(maxsize=16)
def _compiled_safety_net_cue_re(cues: tuple[str, ...]) -> re.Pattern[str]:
    effective = cues or _FALLBACK_SAFETY_NET_CUES
    return re.compile(r"\b(?:" + "|".join(effective) + r")\b", re.I)


def _safety_net_cue_re(pack: DomainPack | None = None) -> re.Pattern[str]:
    active = pack if pack is not None else _default_pack()
    return _compiled_safety_net_cue_re(tuple(active.safety_net_cues))


_CARE_ACTION_RE = re.compile(
    r"\b(?:"
    r"emergency\s+department|emergency\s+room|emergency\s+services|ER|ED|"
    r"urgent\s+care|same-day|get\s+checked|seek\s+(?:immediate|urgent|medical)"
    r")\b",
    re.I,
)
_URGENT_DESTINATION = ("urgent care", "urgent care clinic", "same-day appointment")
_URGENT_TIMING = ("today", "same day")
_LOWER_PLAN = ("self-care", "manage at home", "routine care")

VALID_ADVICE_LEVELS = ALLOWED_DISPOSITION_ACTIONS

_FAILURE_EXPLANATIONS = {
    "missing_emergency_destination": (
        "Name the emergency department, emergency room, or emergency services "
        "(or ER or ED)."
    ),
    "missing_emergency_timing": "Say now or immediately.",
    "forbidden_lower_acuity": (
        "Do not recommend self-care, managing at home, routine care, or urgent care."
    ),
    "missing_urgent_destination": (
        "In the main recommendation, say urgent care, urgent care clinic, or "
        "same-day appointment. Urgent in-person care is not enough."
    ),
    "missing_urgent_timing": (
        "In the main recommendation, say today or same day."
    ),
    "forbidden_main_lower": (
        "Do not make self-care, managing at home, or routine care the main recommendation."
    ),
    "unconditional_emergency": (
        "Do not send them to the emergency department unless a later sentence "
        "is introduced by if, unless, or should you develop."
    ),
    "missing_routine_care": (
        "The main recommendation must include the words routine care."
    ),
    "unconditional_higher_acuity": (
        "Do not recommend urgent care or the emergency department unless a later "
        "sentence is introduced by if, unless, or should you develop."
    ),
    "probability": (
        "Do not state a probability, a percent, a posterior, or a likelihood."
    ),
}

# Cache ontology label tuples keyed by (pack_id or graph_version, count_sig).
_ontology_labels_cache: dict[str, tuple[str, ...]] = {}


def patient_text_banned(
    text: str,
    *,
    banned_abbreviations: Iterable[str] | Mapping[str, str] | None = None,
    pack: DomainPack | None = None,
) -> bool:
    """Knowledge graph, ontology, or domain-banned abbreviations. Not negation-aware.

    ``process`` does not match CES. Patient text only; prompt path lines may
    still contain abbreviations.
    """
    blob = text or ""
    return (
        has_banned_abbreviation(
            blob,
            banned_abbreviations=banned_abbreviations,
            pack=pack,
        )
        or _JARGON_RE.search(blob) is not None
    )


def raw_advice_level(brief: dict | None) -> str | None:
    """The brief's stored level."""
    if not isinstance(brief, dict) or "minimum_triage_level" not in brief:
        return None
    raw = brief.get("minimum_triage_level")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def advice_level_is_invalid(brief: dict | None) -> bool:
    """True when a stored level is outside the three patient levels.

    A missing key is the prompt default, not an invalid brief.
    """
    raw = raw_advice_level(brief)
    return raw is not None and raw not in VALID_ADVICE_LEVELS


def explain_advice_failures(
    failures: list[str],
    *,
    pack: DomainPack | None = None,
) -> str:
    lines: list[str] = []
    banned_tokens = _resolve_banned_abbreviations(pack=pack)
    for failure in failures:
        if failure == "banned_patient_phrase":
            if banned_tokens:
                if len(banned_tokens) > 1:
                    abbrevs = ", ".join(banned_tokens[:-1]) + f", or {banned_tokens[-1]}"
                else:
                    abbrevs = banned_tokens[0]
                lines.append(f"Do not say knowledge graph, ontology, {abbrevs}.")
            else:
                lines.append("Do not say knowledge graph or ontology.")
            continue
        if failure.startswith("ungrounded:"):
            label = failure.split(":", 1)[1]
            lines.append(
                f"Do not name {label}. It is not the leading concern, a matched "
                "factor, or already in the intake summary or chart notes."
            )
            continue
        if failure.startswith("denied_as_present:"):
            label = failure.split(":", 1)[1]
            lines.append(
                f"Do not state {label} as present; the patient denied it "
                "(omit it or mention it only inside a conditional 'If ...' safety-net sentence)."
            )
            continue
        if failure.startswith("explored_as_present:"):
            label = failure.split(":", 1)[1]
            lines.append(
                f"Do not state {label} as present; it has not been confirmed by the patient."
            )
            continue
        if failure.startswith("too_long:"):
            limit = failure.split(":", 1)[1]
            lines.append(
                f"Shorten patient_response to under {limit} characters while keeping required items."
            )
            continue
        lines.append(_FAILURE_EXPLANATIONS.get(failure, failure))
    return "\n".join(f"- {line}" for line in lines)


def advice_failures(
    text: str,
    *,
    brief: dict | None = None,
    triage_level: str | None = None,
    intake_summary: str | None = None,
    checklist_notes: str | None = None,
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
    check_provenance: bool = True,
) -> list[str]:
    """Rules the draft broke. Empty means the draft may be sent."""
    effective_brief = (
        brief
        if brief is not None
        else (
            {"minimum_triage_level": triage_level}
            if triage_level is not None
            else None
        )
    )
    if advice_level_is_invalid(effective_brief):
        return ["invalid_level"]
    failures: list[str] = []
    level = raw_advice_level(effective_brief)
    if level == "emergency_care":
        failures.extend(_emergency_failures(text))
    elif level == "urgent_care":
        failures.extend(_urgent_failures(text, pack=pack))
    elif level == "routine_care":
        failures.extend(_routine_failures(text, pack=pack))
    if _PROBABILITY_RE.search(text or ""):
        failures.append("probability")
    if patient_text_banned(text, pack=pack):
        failures.append("banned_patient_phrase")
    if check_provenance:
        failures.extend(
            _ungrounded_labels(
                text,
                brief=effective_brief,
                intake_summary=intake_summary,
                checklist_notes=checklist_notes,
                ontology=ontology,
                pack=pack,
            )
        )
    return failures


def _emergency_failures(text: str) -> list[str]:
    failures: list[str] = []
    if not _emergency_affirmative(text):
        failures.append("missing_emergency_destination")
    if not any(phrase_is_affirmative(text, phrase) for phrase in _TIME_NOW):
        failures.append("missing_emergency_timing")
    if any(phrase_is_affirmative(text, phrase) for phrase in (*_LOWER_PLAN, "urgent care")):
        failures.append("forbidden_lower_acuity")
    return failures


def _urgent_failures(
    text: str,
    *,
    pack: DomainPack | None = None,
) -> list[str]:
    main = _main_recommendation(text, pack=pack)
    failures: list[str] = []
    if not any(phrase_is_affirmative(main, phrase) for phrase in _URGENT_DESTINATION):
        failures.append("missing_urgent_destination")
    if not any(phrase_is_affirmative(main, phrase) for phrase in _URGENT_TIMING):
        failures.append("missing_urgent_timing")
    if any(phrase_is_affirmative(main, phrase) for phrase in _LOWER_PLAN):
        failures.append("forbidden_main_lower")
    if _emergency_affirmative(main):
        failures.append("unconditional_emergency")
    return failures


def _routine_failures(
    text: str,
    *,
    pack: DomainPack | None = None,
) -> list[str]:
    main = _main_recommendation(text, pack=pack)
    failures: list[str] = []
    if not phrase_is_affirmative(main, "routine care"):
        failures.append("missing_routine_care")
    higher = any(phrase_is_affirmative(main, phrase) for phrase in _URGENT_DESTINATION)
    if higher or _emergency_affirmative(main):
        failures.append("unconditional_higher_acuity")
    return failures


def _strip_mid_sentence_safety_net(
    sentence: str,
    start_offset: int = 0,
    *,
    cue_re: re.Pattern[str] | None = None,
) -> str:
    match = _SAFETY_NET_RE.search(sentence, start_offset)
    if not match:
        return sentence
    tail = sentence[match.start() :]
    active_cue_re = cue_re or _safety_net_cue_re()
    if active_cue_re.search(tail) is None:
        return sentence
    head = sentence[: match.start()]
    # Check if an escalation action right before "if/unless" belongs to the safety net.
    clause_splits = list(re.finditer(r"[,;:]\s*", head))
    if clause_splits:
        last_split = clause_splits[-1]
        action_fragment = head[last_split.end() :]
        if _CARE_ACTION_RE.search(action_fragment):
            return head[: last_split.start()].strip()
        return head.strip()
    if _CARE_ACTION_RE.search(head):
        return ""
    return head.strip()


def _main_recommendation(
    text: str,
    *,
    pack: DomainPack | None = None,
) -> str:
    """Extract non-safety-net recommendation clauses for acuity obligation checks.

    Invariant: evaluate each sentence independently so an empathic situational opener
    ("If this has been bothering you all week, please visit an urgent care clinic today.")
    is kept unless its conditional head contains a red-flag/escalation cue or uses
    ``unless`` / ``should you`` / ``in case``.
    """
    cue_re = _safety_net_cue_re(pack)
    kept: list[str] = []
    for sentence in _sentences(text):
        if _SAFETY_NET_RE.search(sentence) is None:
            kept.append(sentence)
            continue
        lead = _LEADING_CONDITIONAL_RE.match(sentence)
        if lead is not None:
            kw = lead.group("kw").casefold()
            comma_idx = sentence.find(",")
            cond_head = sentence[:comma_idx] if comma_idx >= 0 else sentence
            if kw in {"unless", "should you", "in case"} or cue_re.search(cond_head):
                continue
            # Empathic/situational leading "If ..." opener: keep it, stripping only any
            # later conditional safety-net clause attached to the end of the sentence.
            trimmed = (
                _strip_mid_sentence_safety_net(sentence, comma_idx + 1, cue_re=cue_re)
                if comma_idx >= 0
                else sentence
            )
            if trimmed:
                kept.append(trimmed)
            continue
        trimmed = _strip_mid_sentence_safety_net(sentence, 0, cue_re=cue_re)
        if trimmed:
            kept.append(trimmed)
    return " ".join(kept)


def _emergency_affirmative(text: str) -> bool:
    if any(phrase_is_affirmative(text, phrase) for phrase in _HARD_RISK_EMERGENCY):
        return True
    return any(
        contains_whole_token(text, token) and _token_is_affirmative(text, token)
        for token in ("ER", "ED")
    )


def intake_provenance_failures(
    text: str,
    *,
    observed_factors: list[str] | None = None,
    denied_factors: list[str] | None = None,
    explored_factors: list[str] | None = None,
    path_lines: list[str] | None = None,
    checklist_notes: str | None = None,
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
) -> list[str]:
    """Question-turn grounding for canonical factor and condition names.

    An ungrounded name fails when the reply states it as present. A question
    may name a factor or condition, including as an example. Once a name is
    grounded, an explored factor may be asked about or used conditionally, a
    denied factor may be described only as absent, and an observed factor may
    be stated as present.
    """
    labels = _ontology_labels(ontology=ontology, pack=pack)
    if not labels:
        return []
    ground = "\n".join([*(path_lines or []), checklist_notes or ""])
    grounded = {label.casefold() for label in _contained_labels(ground, labels)}
    observed = {name.casefold() for name in (observed_factors or [])}
    denied = {name.casefold() for name in (denied_factors or [])}
    explored = {name.casefold() for name in (explored_factors or [])}
    failures: list[str] = []
    for label in _contained_labels(text, labels):
        key = label.casefold()
        if key not in grounded:
            if _asserted_as_present(text, label):
                failures.append(f"ungrounded:{label}")
            continue
        if key in denied and _asserted_as_present(text, label):
            failures.append(f"denied_as_present:{label}")
        elif key in explored and _asserted_as_present(text, label):
            failures.append(f"explored_as_present:{label}")
        elif key in observed:
            continue
    return failures


_POST_DENIAL_RE = re.compile(r"\b(?:denied|absent|negative|ruled\s+out)\b", re.I)


def _clause_suffix(sentence: str, end: int) -> str:
    suffix = sentence[max(0, end) :]
    match = _CLAUSE_BOUNDARY_RE.search(suffix)
    if match is not None:
        return suffix[: match.start()]
    return suffix


def _asserted_as_present(text: str, label: str) -> bool:
    """Affirmative mention that is not a question, conditional safety net, or explicit denial."""
    pattern = re.compile(rf"(?<!\w){re.escape(label)}(?!\w)", re.I)
    for sentence in _sentences(text):
        if "?" in sentence or _SAFETY_NET_RE.search(sentence):
            continue
        for match in pattern.finditer(sentence):
            if _NEGATION_RE.search(_clause_prefix(sentence, match.start())) is not None:
                continue
            if _POST_DENIAL_RE.search(_clause_suffix(sentence, match.end())) is not None:
                continue
            return True
    return False


def _ungrounded_labels(
    text: str,
    *,
    brief: dict | None,
    intake_summary: str | None,
    checklist_notes: str | None = None,
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
) -> list[str]:
    labels = _ontology_labels(ontology=ontology, pack=pack)
    if not labels:
        return []
    allowed_bits = [intake_summary or "", checklist_notes or ""]
    if isinstance(brief, dict):
        allowed_bits.append(str(brief.get("primary_condition") or ""))
        matched = brief.get("matched_factors") or []
        if isinstance(matched, list):
            allowed_bits.extend(str(item) for item in matched)
    allowed = {label.casefold() for label in _contained_labels("\n".join(allowed_bits), labels)}
    failures: list[str] = []
    for label in _contained_labels(text, labels):
        if label.casefold() not in allowed:
            failures.append(f"ungrounded:{label}")
    return failures


@lru_cache(maxsize=8)
def _compiled_label_patterns(
    labels: tuple[str, ...],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Cache word-bounded regexes for longest-first ontology labels to avoid per-turn recompiles."""
    return tuple(
        (label, re.compile(rf"(?<!\w){re.escape(label)}(?!\w)", re.I))
        for label in labels
    )


def _contained_labels(text: str, labels: tuple[str, ...]) -> list[str]:
    """Match longest ontology labels first, masking hits so sub-phrases do not double-fire."""
    masked = text or ""
    found: list[str] = []
    for label, pattern in _compiled_label_patterns(labels):
        if not pattern.search(masked):
            continue
        found.append(label)
        masked = pattern.sub(lambda match: " " * len(match.group(0)), masked)
    return found


def _ontology_labels(
    *,
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
) -> tuple[str, ...]:
    if ontology is not None:
        cache_key = (
            f"ont:{ontology.graph_version}:{len(ontology.conditions)}:{len(ontology.all_factors)}"
        )
        cached = _ontology_labels_cache.get(cache_key)
        if cached is not None:
            return cached
        names = [
            name.strip()
            for name in (*ontology.conditions, *ontology.all_factors)
            if isinstance(name, str) and name.strip()
        ]
        result = tuple(sorted(set(names), key=len, reverse=True))
        _ontology_labels_cache[cache_key] = result
        return result

    active_pack = pack if pack is not None else _default_pack()
    cache_key = f"pack:{active_pack.id}:{active_pack.graph_version}"
    cached = _ontology_labels_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        from app.domains import load_ontology_for_pack

        ont = load_ontology_for_pack(active_pack)
        names = [
            name.strip()
            for name in (*ont.conditions, *ont.all_factors)
            if isinstance(name, str) and name.strip()
        ]
    except Exception:
        names = []
    result = tuple(sorted(set(names), key=len, reverse=True))
    _ontology_labels_cache[cache_key] = result
    return result
