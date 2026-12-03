"""Deterministic ontology ``Factor`` matcher and sticky session ``factor_states``.

Architecture and clinical invariants:
- Graph ``Factor`` matching is 100% deterministic (no LLM factor-matching pass):
  each turn scores checklist row deltas (:func:`checklist_row_deltas`) alongside a
  raw ``user_message`` (``kind="other"``) pass against :mod:`app.services.rag.factor_patterns`.
- Polarity is resolved per span inside the patient's utterance via
  :mod:`app.services.rag.factor_polarity`.
- Same-turn explicit message denials outrank unanchored checklist-fragment affirmations
  (:func:`_reconcile_same_turn_denials`, :func:`merge_factor_states`), preventing
  negation-stripped NER/encoder spans from flipping a denial into a red-flag affirm.
- Enricher ``span_decisions`` of ``deny`` or ``skip`` override a regex affirm on the
  same words. The enricher chooses the span; this module only maps the span text.
- Disposition GraphRAG and Bayesian inference seed directly from sticky
  ``state["factor_states"]`` (:func:`factor_matches_from_states`) rather than
  re-matching historical checklist rows without their original utterance context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.schemas import ChecklistItem, ChecklistItemDump
from app.services.graphrag.neo4j_config import DEFAULT_INVENTORY_PATH
from app.services.graphrag.schemas import FactorMatch, FactorMention
from app.services.rag.factor_patterns import (
    THRESHOLD_GATED_FACTORS,
    _age_implies_over_50,
    _norm,
    _severity_implies_not_severe,
    _severity_implies_severe,
    _sex_factor,
    build_factor_patterns,
    load_factor_names,
)
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
    FactorPolarity,
    map_span_into_message,
    polarity_for_span,
)


@dataclass(frozen=True)
class _Hit:
    factor_name: str
    method: str
    score: float
    polarity: FactorPolarity
    start: int
    end: int


def collect_candidate_factor_spans(text: str) -> list[dict[str, Any]]:
    """Verbatim pattern spans in ``text``, without ontology Factor names.

    These fill gaps GliNER left, such as ``leg weakness`` when GliNER only
    marked ``leg``. The enricher sees the words, not the Factor they map to.
    """
    raw = (text or "").strip()
    if not raw:
        return []
    found: list[tuple[int, int, str]] = []
    for fp in build_factor_patterns(str(DEFAULT_INVENTORY_PATH)):
        for pat in fp.patterns:
            for match in pat.finditer(raw):
                start, end = match.start(), match.end()
                snippet = raw[start:end].strip()
                if len(snippet) < 3:
                    continue
                lead = len(raw[start:end]) - len(raw[start:end].lstrip())
                trail = len(raw[start:end]) - len(raw[start:end].rstrip())
                start += lead
                end -= trail
                if end - start < 3:
                    continue
                found.append((start, end, raw[start:end]))
    found.sort(key=lambda item: (item[1] - item[0], -item[0]), reverse=True)
    kept: list[tuple[int, int, str]] = []
    for start, end, snippet in found:
        if any(start < kept_end and kept_start < end for kept_start, kept_end, _ in kept):
            continue
        kept.append((start, end, snippet))
    kept.sort(key=lambda item: item[0])
    return [
        {
            "text": snippet,
            "start": start,
            "end": end,
            "kind": "ner_entity",
            "label": "symptom",
            "source": "pattern_span",
        }
        for start, end, snippet in kept
    ]


def _decision_for_hit(
    text: str,
    start: int,
    end: int,
    source_message: str | None,
    decisions: list[dict[str, Any]] | None,
) -> str | None:
    """``deny`` or ``skip`` when this hit is one of the enricher's decided spans."""
    if not decisions:
        return None
    snippet = text[start:end].casefold().strip()
    mapped: tuple[int, int] | None = None
    if source_message:
        ctx, mapped_start, mapped_end = map_span_into_message(
            text, start, end, source_message
        )
        if ctx == source_message:
            mapped = (mapped_start, mapped_end)
    found: str | None = None
    for row in decisions:
        decision = str(row.get("decision") or "")
        if decision not in {"deny", "skip"}:
            continue
        span_text = str(row.get("text") or "").casefold().strip()
        exact = bool(span_text) and snippet == span_text
        row_start = row.get("start")
        row_end = row.get("end")
        has_offsets = (
            isinstance(row_start, int)
            and isinstance(row_end, int)
            and not isinstance(row_start, bool)
        )
        if decision == "deny":
            blocked = exact
            if not blocked and mapped is not None and has_offsets:
                blocked = mapped[0] < row_end and row_start < mapped[1]
            if blocked:
                return "deny"
            continue
        if decision == "skip":
            blocked = exact
            if not blocked and mapped is not None and has_offsets:
                blocked = row_start <= mapped[0] and mapped[1] <= row_end
            if blocked:
                found = found or "skip"
    return found


def match_is_affirmed(match: FactorMatch) -> bool:
    """True when this match may seed traversal / matched_factors."""
    if not match.factor_name:
        return False
    return match.polarity != FACTOR_STATE_DENIED


def affirmed_factor_names(matches: list[FactorMatch]) -> list[str]:
    """Unique affirmed Factor names, including extra mentions on mixed items."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(name: str | None) -> None:
        if name and name not in seen:
            seen.add(name)
            out.append(name)

    for match in matches:
        if match_is_affirmed(match):
            _add(match.factor_name)
        for mention in match.mentions:
            if mention.polarity == FACTOR_STATE_AFFIRMED:
                _add(mention.factor_name)
    return out


def _item_text_from_match(match: FactorMatch) -> str:
    item = match.checklist_item or {}
    return str(item.get("text") or "").strip()


def _item_source_from_match(match: FactorMatch) -> str:
    item = match.checklist_item or {}
    return str(item.get("source") or "").strip()


def _is_anchored_affirmation_in_message(
    item_text: str,
    source_message: str,
) -> bool:
    if not item_text or not source_message:
        return False
    ctx, s, e = map_span_into_message(item_text, 0, len(item_text), source_message)
    if ctx != source_message:
        return False
    return polarity_for_span(ctx, s, e) == FACTOR_STATE_AFFIRMED


def _reconcile_same_turn_denials(
    delta_matches: list[FactorMatch],
    msg_matches: list[FactorMatch],
    source_message: str,
) -> list[FactorMatch]:
    """Prevent unanchored checklist fragments from overriding explicit message denials."""
    if not delta_matches or not msg_matches or not source_message:
        return [*delta_matches, *msg_matches]

    msg_denied: set[str] = set()
    anchored_affirmed: set[str] = set()
    for m in msg_matches:
        if m.factor_name:
            if m.polarity == FACTOR_STATE_DENIED:
                msg_denied.add(m.factor_name)
            elif m.polarity == FACTOR_STATE_AFFIRMED:
                anchored_affirmed.add(m.factor_name)
        for mention in m.mentions:
            if mention.polarity == FACTOR_STATE_DENIED:
                msg_denied.add(mention.factor_name)
            elif mention.polarity == FACTOR_STATE_AFFIRMED:
                anchored_affirmed.add(mention.factor_name)

    for m in delta_matches:
        item_text = _item_text_from_match(m)
        if not _is_anchored_affirmation_in_message(item_text, source_message):
            continue
        if m.factor_name and m.polarity == FACTOR_STATE_AFFIRMED:
            anchored_affirmed.add(m.factor_name)
        for mention in m.mentions:
            if mention.polarity == FACTOR_STATE_AFFIRMED:
                anchored_affirmed.add(mention.factor_name)

    override_to_denied = msg_denied - anchored_affirmed
    if not override_to_denied:
        return [*delta_matches, *msg_matches]

    adjusted: list[FactorMatch] = []
    for m in delta_matches:
        new_pol = m.polarity
        if m.factor_name in override_to_denied and m.polarity == FACTOR_STATE_AFFIRMED:
            new_pol = FACTOR_STATE_DENIED
        new_mentions = [
            mention.model_copy(update={"polarity": FACTOR_STATE_DENIED})
            if (
                mention.factor_name in override_to_denied
                and mention.polarity == FACTOR_STATE_AFFIRMED
            )
            else mention
            for mention in m.mentions
        ]
        if new_pol != m.polarity or new_mentions != list(m.mentions):
            m = m.model_copy(update={"polarity": new_pol, "mentions": new_mentions})
        adjusted.append(m)
    return [*adjusted, *msg_matches]


def apply_neuro_entailment(states: dict[str, str]) -> dict[str, str]:
    """Bilateral neuro deficit entails the matching unilateral factor.

    An affirmed bilateral finding wins over a unilateral denial in the same map.
    A bilateral denial alone does not deny the unilateral factor. A unilateral
    denial does deny the bilateral factor when that bilateral factor is not affirmed.
    """
    out = dict(states)
    if out.get("Bilat neuro motor deficit") == FACTOR_STATE_AFFIRMED:
        out["Neuro motor deficit"] = FACTOR_STATE_AFFIRMED
    if out.get("Bilat neuro sensory deficit") == FACTOR_STATE_AFFIRMED:
        out["Neuro sensory deficit"] = FACTOR_STATE_AFFIRMED
    if (
        out.get("Neuro motor deficit") == FACTOR_STATE_DENIED
        and out.get("Bilat neuro motor deficit") != FACTOR_STATE_AFFIRMED
    ):
        out["Bilat neuro motor deficit"] = FACTOR_STATE_DENIED
    if (
        out.get("Neuro sensory deficit") == FACTOR_STATE_DENIED
        and out.get("Bilat neuro sensory deficit") != FACTOR_STATE_AFFIRMED
    ):
        out["Bilat neuro sensory deficit"] = FACTOR_STATE_DENIED
    return out


def merge_factor_states(
    existing: dict[str, str] | None,
    matches: list[FactorMatch],
) -> dict[str, str]:
    """Sticky per-session polarity: later affirms override denials and vice versa.

    Explicit ``unknown`` (patient said they do not know) is kept across idle
    merges so a later regex fallback cannot reopen the ask. On the same turn,
    an explicit span-grounded ``denied`` from ``user_message`` is not
    overwritten by an unanchored checklist-fragment ``affirmed``.
    """
    out = {
        key: value
        for key, value in (existing or {}).items()
        if value in {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED, FACTOR_STATE_UNKNOWN}
    }
    msg_rows = [m for m in matches if _item_source_from_match(m) == "user_message"]
    msg_text = _item_text_from_match(msg_rows[0]) if msg_rows else ""

    turn: dict[str, set[str]] = {}
    msg_denied: set[str] = set()
    anchored_affirmed: set[str] = set()

    def _note(
        name: str | None,
        polarity: str | None,
        *,
        is_msg_row: bool,
        anchored_affirm: bool,
    ) -> None:
        if not name or polarity not in {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED}:
            return
        turn.setdefault(name, set()).add(polarity)
        if polarity == FACTOR_STATE_DENIED and is_msg_row:
            msg_denied.add(name)
        if polarity == FACTOR_STATE_AFFIRMED and anchored_affirm:
            anchored_affirmed.add(name)

    for match in matches:
        src = _item_source_from_match(match)
        is_msg = src == "user_message"
        item_text = _item_text_from_match(match)
        anchored = (
            not msg_text
            or is_msg
            or src in {"llm", "factor_states"}
            or _is_anchored_affirmation_in_message(item_text, msg_text)
        )
        if match.factor_name:
            _note(
                match.factor_name,
                match.polarity or (FACTOR_STATE_AFFIRMED if match.factor_name else None),
                is_msg_row=is_msg,
                anchored_affirm=anchored,
            )
        for mention in match.mentions:
            _note(
                mention.factor_name,
                mention.polarity,
                is_msg_row=is_msg,
                anchored_affirm=anchored,
            )

    for name, polarities in turn.items():
        if name in msg_denied and name not in anchored_affirmed:
            out[name] = FACTOR_STATE_DENIED
        elif FACTOR_STATE_AFFIRMED in polarities:
            out[name] = FACTOR_STATE_AFFIRMED
        elif FACTOR_STATE_DENIED in polarities:
            out[name] = FACTOR_STATE_DENIED
    return apply_neuro_entailment(out)


def gap_fill_factor_states(
    existing: dict[str, str] | None,
    matches: list[FactorMatch],
) -> dict[str, str]:
    """Add regex polarities only for Factors the LLM (or prior state) did not name."""
    out = dict(existing or {})
    incoming = merge_factor_states({}, matches)
    for name, polarity in incoming.items():
        if name not in out:
            out[name] = polarity
    return out


def drop_denied_factor_matches(
    matches: list[FactorMatch],
    factor_states: dict[str, str] | None,
) -> list[FactorMatch]:
    """Keep traversal from seeding Factors the session already denied."""
    denied = {
        name
        for name, polarity in (factor_states or {}).items()
        if polarity == FACTOR_STATE_DENIED
    }
    if not denied:
        return matches
    kept: list[FactorMatch] = []
    for match in matches:
        if match.factor_name in denied:
            continue
        mentions = [m for m in match.mentions if m.factor_name not in denied]
        if mentions != list(match.mentions):
            match = match.model_copy(update={"mentions": mentions})
        kept.append(match)
    return kept


def apply_factor_states(state: dict, matches: list[FactorMatch]) -> dict[str, str]:
    merged = merge_factor_states(state.get("factor_states"), matches)
    state["factor_states"] = merged
    return merged


def _row_id(row: Any) -> str:
    if isinstance(row, dict):
        return str(row.get("id") or "").strip()
    return str(getattr(row, "id", None) or "").strip()


def _row_signature(row: Any) -> tuple[str, str, str]:
    if isinstance(row, dict):
        return (
            str(row.get("text") or "").strip(),
            str(row.get("kind") or "").strip(),
            str(row.get("label") or "").strip(),
        )
    return (
        str(getattr(row, "text", None) or "").strip(),
        str(getattr(row, "kind", None) or "").strip(),
        str(getattr(row, "label", None) or "").strip(),
    )


def checklist_row_deltas(
    prior: list[Any] | None,
    current: list[Any] | None,
) -> list[Any]:
    """Rows whose id is new or whose (text, kind, label) changed this turn."""
    prior_rows = list(prior or [])
    current_rows = list(current or [])
    prior_by_id: dict[str, Any] = {}
    for row in prior_rows:
        rid = _row_id(row)
        if rid:
            prior_by_id[rid] = row
    out: list[Any] = []
    for row in current_rows:
        rid = _row_id(row)
        if not rid or rid not in prior_by_id:
            out.append(row)
            continue
        if _row_signature(row) != _row_signature(prior_by_id[rid]):
            out.append(row)
    return out


def compact_factor_matching_log(matches: list[FactorMatch]) -> list[dict[str, Any]]:
    """Per-turn matcher slice for extraction_history."""
    rows: list[dict[str, Any]] = []
    for match in matches:
        item = match.checklist_item or {}
        entry: dict[str, Any] = {
            "text": str(item.get("text") or ""),
            "kind": str(item.get("kind") or ""),
            "factor_name": match.factor_name,
            "polarity": match.polarity,
            "match_method": match.match_method,
        }
        if match.mentions:
            entry["mentions"] = [
                {
                    "factor_name": m.factor_name,
                    "polarity": m.polarity,
                    "match_method": m.match_method,
                }
                for m in match.mentions
            ]
        rows.append(entry)
    return rows


def factor_matches_from_states(
    factor_states: dict[str, str] | None,
) -> list[FactorMatch]:
    """Synthetic matches from sticky interview polarities (disposition seeds)."""
    out: list[FactorMatch] = []
    for name, polarity in (factor_states or {}).items():
        if polarity not in {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED}:
            continue
        if not name:
            continue
        out.append(
            FactorMatch(
                checklist_item={
                    "text": name,
                    "kind": "other",
                    "source": "factor_states",
                    "label": "",
                },
                factor_name=name,
                match_method="factor_states",
                match_score=1.0,
                polarity=polarity,  # type: ignore[arg-type]
            )
        )
    return out


def _force_match_denied(match: FactorMatch) -> FactorMatch:
    """Stamp an enricher denial onto every Factor this span text mapped to."""
    mentions = [
        mention.model_copy(
            update={"polarity": FACTOR_STATE_DENIED, "match_method": "enricher_span"}
        )
        for mention in match.mentions
        if mention.factor_name
    ]
    if not match.factor_name and not mentions:
        return match
    return match.model_copy(
        update={
            "polarity": FACTOR_STATE_DENIED if match.factor_name else match.polarity,
            "match_method": "enricher_span" if match.factor_name else match.match_method,
            "mentions": mentions,
        }
    )


def _matches_for_denied_spans(
    decisions: list[dict[str, Any]] | None,
    factors: tuple[str, ...],
    patterns: tuple,
) -> list[FactorMatch]:
    out: list[FactorMatch] = []
    for row in decisions or []:
        if str(row.get("decision") or "") != "deny":
            continue
        text = str(row.get("text") or "").strip()
        if len(text) < 3:
            continue
        item = ChecklistItem(
            text=text,
            kind=str(row.get("kind") or "ner_entity"),
            source="enricher_span",
            label=str(row.get("label") or "symptom"),
        )
        match = _match_item_to_factor(
            item,
            factors,
            patterns,
            source_message=text,
            span_decisions=[row],
        )
        forced = _force_match_denied(match)
        if forced.factor_name or forced.mentions:
            out.append(forced)
    return out


def match_turn_to_factors(
    *,
    prior_checklist: list[Any] | None,
    current_checklist: list[Any] | None,
    source_message: str | None = None,
    span_decisions: list[dict[str, Any]] | None = None,
) -> list[FactorMatch]:
    """Match this turn's checklist deltas. Utterance is polarity context only.

    A message-only regex pass (``kind=other``) still records volunteered denials.
    Kind-scoped aliases do not apply to that pass. Enricher ``deny`` / ``skip``
    decisions override an affirm on those same words.
    """
    deltas = checklist_row_deltas(prior_checklist, current_checklist)
    delta_matches: list[FactorMatch] = []
    if deltas:
        delta_matches = match_checklist_to_factors(
            deltas,
            source_message=source_message,
            span_decisions=span_decisions,
        )
    message = (source_message or "").strip()
    msg_matches: list[FactorMatch] = []
    if message:
        msg_matches = match_checklist_to_factors(
            [
                ChecklistItem(
                    text=message,
                    kind="other",
                    source="user_message",
                    label="",
                )
            ],
            source_message=message,
            span_decisions=span_decisions,
        )
    reconciled = _reconcile_same_turn_denials(delta_matches, msg_matches, message)
    if not span_decisions:
        return reconciled
    inv = str(DEFAULT_INVENTORY_PATH)
    denied_span_matches = _matches_for_denied_spans(
        span_decisions,
        load_factor_names(inv),
        build_factor_patterns(inv),
    )
    return [*reconciled, *denied_span_matches]


def update_factor_states_from_checklist(
    state: dict,
) -> dict[str, str]:
    """Refresh ``state['factor_states']`` from the current checklist + user text.

    The raw message is scored as well so a denial still lands when the encoder
    stored a negation-stripped entity span.
    """
    checklist = state.get("clinical_checklist") or []
    message = str(state.get("message") or state.get("message_normalized") or "").strip()
    delta_matches = match_checklist_to_factors(
        checklist,
        source_message=message or None,
    )
    msg_matches: list[FactorMatch] = []
    if message:
        msg_matches = match_checklist_to_factors(
            [
                ChecklistItem(
                    text=message,
                    kind="other",
                    source="user_message",
                    label="",
                )
            ],
            source_message=message,
        )
    matches = _reconcile_same_turn_denials(delta_matches, msg_matches, message)
    return apply_factor_states(state, matches)


def _polarity_at(
    item_text: str,
    start: int,
    end: int,
    source_message: str | None,
) -> str:
    ctx, mapped_start, mapped_end = map_span_into_message(
        item_text, start, end, source_message
    )
    return polarity_for_span(ctx, mapped_start, mapped_end)


def _first_token_span(text: str, tokens: set[str]) -> tuple[int, int] | None:
    low = text.casefold()
    best: tuple[int, int] | None = None
    for token in tokens:
        if not token:
            continue
        match = re.search(rf"\b{re.escape(token)}\b", low)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), match.end())
    return best


def _mention(hit: _Hit) -> FactorMention:
    return FactorMention(
        factor_name=hit.factor_name,
        polarity=hit.polarity,
        match_method=hit.method,
        match_score=hit.score,
    )


def _match_from_hits(
    dumped: dict,
    hits: list[_Hit],
    *,
    fallback: FactorMatch | None = None,
) -> FactorMatch:
    if not hits:
        return fallback or FactorMatch(
            checklist_item=dumped, match_method="none", match_score=0.0
        )
    mentions = [_mention(hit) for hit in hits]
    affirmed = [hit for hit in hits if hit.polarity == FACTOR_STATE_AFFIRMED]
    denied = [hit for hit in hits if hit.polarity == FACTOR_STATE_DENIED]
    primary = max(affirmed or denied, key=lambda hit: hit.score)
    return FactorMatch(
        checklist_item=dumped,
        factor_name=primary.factor_name,
        match_method=primary.method,
        match_score=primary.score,
        polarity=primary.polarity,
        mentions=mentions,
    )


def _match_item_to_factor(
    item: ChecklistItem,
    factors: tuple[str, ...],
    patterns: tuple,
    *,
    source_message: str | None = None,
    span_decisions: list[dict[str, Any]] | None = None,
) -> FactorMatch:
    text = (item.text or "").strip()
    dumped = item.model_dump(exclude_none=True)
    if not text:
        return FactorMatch(checklist_item=dumped, match_method="empty", match_score=0.0)

    low = _norm(text)
    factor_set = set(factors)
    hits: list[_Hit] = []
    seen: dict[tuple[str, str], int] = {}

    def _add(
        factor: str,
        method: str,
        score: float,
        start: int,
        end: int,
        *,
        polarity: FactorPolarity | None = None,
    ) -> None:
        resolved = polarity or _polarity_at(text, start, end, source_message)
        forced = _decision_for_hit(text, start, end, source_message, span_decisions)
        if forced == "deny":
            resolved = FACTOR_STATE_DENIED
        elif forced == "skip" and resolved == FACTOR_STATE_AFFIRMED:
            return
        if resolved == FACTOR_STATE_UNKNOWN:
            return
        polarity = resolved
        key = (factor, polarity)
        hit = _Hit(
            factor_name=factor,
            method=method,
            score=score,
            polarity=polarity,
            start=start,
            end=end,
        )
        # Same factor and polarity keeps one hit. A later higher score replaces
        # it so an llm_kg hit (0.92) outranks a plain regex hit (0.9).
        previous = seen.get(key)
        if previous is not None:
            if score > hits[previous].score:
                hits[previous] = hit
            return
        seen[key] = len(hits)
        hits.append(hit)

    # Invariant: demographic age/sex and symptom_severity rows are strictly gated by
    # threshold/value predicates ("Age over 50", "Severe pain", "Male sex"/"Female sex")
    # and return early when below threshold so sub-threshold rows never fall through to
    # general lexical or fuzzy matching.
    if item.kind == "demographic" and item.label == "age":
        if _age_implies_over_50(text) and "Age over 50" in factor_set:
            _add("Age over 50", "checklist_kind", 1.0, 0, len(text))
            return _match_from_hits(dumped, hits)
        # Under-50 (or non-numeric) age rows must not match via other shortcuts.
        return FactorMatch(
            checklist_item=dumped,
            factor_name=None,
            match_method="none",
            match_score=0.0,
        )

    if item.kind == "severity" and item.label == "symptom_severity":
        if "Severe pain" in factor_set:
            pol = _polarity_at(text, 0, len(text), source_message)
            if _severity_implies_severe(text):
                resolved_sev = (
                    FACTOR_STATE_DENIED
                    if pol == FACTOR_STATE_DENIED
                    else FACTOR_STATE_AFFIRMED
                )
                _add(
                    "Severe pain",
                    "checklist_kind",
                    1.0,
                    0,
                    len(text),
                    polarity=resolved_sev,
                )
                return _match_from_hits(dumped, hits)
            if _severity_implies_not_severe(text) and pol != FACTOR_STATE_DENIED:
                _add(
                    "Severe pain",
                    "checklist_kind",
                    1.0,
                    0,
                    len(text),
                    polarity=FACTOR_STATE_DENIED,
                )
                return _match_from_hits(dumped, hits)
        return FactorMatch(
            checklist_item=dumped,
            factor_name=None,
            match_method="none",
            match_score=0.0,
        )

    if item.kind == "demographic" and item.label == "sex":
        sex_factor = _sex_factor(text)
        if sex_factor and sex_factor in factor_set:
            _add(sex_factor, "checklist_kind", 1.0, 0, len(text))
            return _match_from_hits(dumped, hits)

    for fp in patterns:
        if fp.checklist_kinds and item.kind not in fp.checklist_kinds:
            continue
        if fp.checklist_labels and item.label not in fp.checklist_labels:
            continue
        if fp.checklist_kinds and fp.checklist_labels and fp.factor_name in factor_set:
            # Sex / age / severity handled above with text predicates.
            if item.kind == "demographic" and item.label in ("sex", "age"):
                continue
            if item.kind == "severity" and item.label == "symptom_severity":
                continue
            span_start, span_end = 0, len(text)
            for pat in fp.patterns:
                found = pat.search(text) or pat.search(low)
                if found:
                    span_start, span_end = found.start(), found.end()
                    break
            _add(fp.factor_name, "checklist_kind", 0.95, span_start, span_end)
            continue

        for pat in fp.patterns:
            found_all = list(pat.finditer(text))
            target_is_low = False
            if not found_all:
                found_all = list(pat.finditer(low))
                target_is_low = True
            if not found_all:
                continue
            score = 0.98 if fp.priority >= 10 else 0.9
            method = "regex" if fp.priority < 10 else "checklist_kind"
            for found in found_all:
                if target_is_low and len(low) != len(text):
                    _add(fp.factor_name, method, score, 0, len(text))
                else:
                    _add(fp.factor_name, method, score, found.start(), found.end())

    kg_raw = item.kg_factors or ""
    if kg_raw.strip():
        for part in kg_raw.split(";"):
            factor = part.strip()
            if factor in factor_set and factor not in THRESHOLD_GATED_FACTORS:
                _add(factor, "llm_kg", 0.92, 0, len(text))

    if hits:
        return _match_from_hits(dumped, hits)

    best_name: str | None = None
    best_score = 0.0
    best_tokens: set[str] = set()
    text_tokens = set(low.split())
    for factor in factors:
        factor_low = _norm(factor)
        if low == factor_low:
            _add(factor, "factor_name_exact", 1.0, 0, len(text))
            return _match_from_hits(dumped, hits)
        if item.kind == "demographic" and item.label == "sex":
            continue
        factor_tokens = set(factor_low.split())
        if not factor_tokens:
            continue
        overlap = len(text_tokens & factor_tokens) / len(factor_tokens)
        score = overlap * 0.75
        if score > best_score:
            best_score = score
            best_name = factor
            best_tokens = factor_tokens

    if best_name and best_score >= 0.75:
        span = _first_token_span(text, best_tokens) or (0, len(text))
        polarity = _polarity_at(text, span[0], span[1], source_message)
        # Fuzzy denials score higher than affirmations (the phrase contains the
        # factor name). Never affirm from fuzzy when the span is negated.
        if polarity == FACTOR_STATE_DENIED:
            _add(best_name, "fuzzy_fallback", best_score, span[0], span[1])
            return _match_from_hits(dumped, hits)
        if polarity == FACTOR_STATE_AFFIRMED:
            return FactorMatch(
                checklist_item=dumped,
                factor_name=best_name,
                match_method="fuzzy_fallback",
                match_score=best_score,
                polarity=FACTOR_STATE_AFFIRMED,
                mentions=[
                    FactorMention(
                        factor_name=best_name,
                        polarity=FACTOR_STATE_AFFIRMED,
                        match_method="fuzzy_fallback",
                        match_score=best_score,
                    )
                ],
            )

    return FactorMatch(
        checklist_item=dumped,
        factor_name=None,
        match_method="none",
        match_score=best_score,
    )


def _gap_for_match(match: FactorMatch) -> dict[str, str] | None:
    """Classify coverage gaps / suspect matches for session audit."""
    item = match.checklist_item or {}
    kind = str(item.get("kind") or "")
    label = str(item.get("label") or "")
    text = str(item.get("text") or "").strip()

    if match.match_method == "empty":
        return {
            "code": "empty_text",
            "detail": "Checklist item has empty text; no Factor can be matched.",
        }
    if kind == "severity" and label == "symptom_severity" and not match.factor_name:
        return {
            "code": "severity_below_threshold",
            "detail": (
                f"Severity {text!r} did not meet severe criteria "
                "(numeric ≥7 or severe-class words)."
            ),
        }
    if kind == "demographic" and label == "age" and not match.factor_name:
        return {
            "code": "age_below_threshold",
            "detail": f"Age {text!r} did not imply ≥50; Age over 50 not applied.",
        }
    if kind == "demographic" and label == "sex" and not match.factor_name:
        return {
            "code": "sex_unresolved",
            "detail": f"Sex text {text!r} did not map to Male sex / Female sex.",
        }
    if (
        match.match_method == "fuzzy_fallback"
        and match.factor_name
        and match.polarity != FACTOR_STATE_DENIED
    ):
        return {
            "code": "fuzzy_match",
            "detail": (
                f"Low-confidence fuzzy attach of {text!r} → {match.factor_name!r} "
                f"(score={match.match_score:.2f}); review for false positive."
            ),
        }
    if not match.factor_name:
        return {
            "code": "unmatched",
            "detail": (
                f"No graph Factor matched for {text!r} "
                f"(kind={kind!r}, label={label!r})."
            ),
        }
    return None


def build_factor_matching_audit(
    matches: list[FactorMatch],
) -> dict[str, Any]:
    """Serialize per-item factor matching decisions for session / UI logging."""
    items: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    methods: dict[str, int] = {}
    matched_names: list[str] = []
    denied_names: list[str] = []
    seen_factors: set[str] = set()
    seen_denied: set[str] = set()

    for match in matches:
        gap = _gap_for_match(match)
        status = "matched" if match_is_affirmed(match) else "unmatched"
        if match.factor_name and match.polarity == FACTOR_STATE_DENIED:
            status = "denied"
        if gap and gap["code"] in {
            "severity_below_threshold",
            "age_below_threshold",
            "sex_unresolved",
        }:
            status = "gated"
        entry: dict[str, Any] = {
            "checklist_item": dict(match.checklist_item or {}),
            "factor_name": match.factor_name,
            "match_method": match.match_method,
            "match_score": round(float(match.match_score), 4),
            "status": status,
            "polarity": match.polarity,
            "gap": gap,
        }
        items.append(entry)
        methods[match.match_method] = methods.get(match.match_method, 0) + 1
        if match_is_affirmed(match) and match.factor_name not in seen_factors:
            seen_factors.add(match.factor_name)
            matched_names.append(match.factor_name)
        if match.polarity == FACTOR_STATE_DENIED and match.factor_name:
            if match.factor_name not in seen_denied:
                seen_denied.add(match.factor_name)
                denied_names.append(match.factor_name)
        for mention in match.mentions:
            if mention.polarity == FACTOR_STATE_DENIED:
                if mention.factor_name not in seen_denied:
                    seen_denied.add(mention.factor_name)
                    denied_names.append(mention.factor_name)
            elif mention.polarity == FACTOR_STATE_AFFIRMED:
                if mention.factor_name not in seen_factors:
                    seen_factors.add(mention.factor_name)
                    matched_names.append(mention.factor_name)
        if gap:
            gaps.append(
                {
                    "code": gap["code"],
                    "detail": gap["detail"],
                    "checklist_item": entry["checklist_item"],
                    "factor_name": match.factor_name,
                    "match_method": match.match_method,
                    "match_score": entry["match_score"],
                }
            )

    unmatched = [e for e in items if not e["factor_name"]]
    return {
        "summary": {
            "checklist_items": len(items),
            "matched_count": len(matched_names),
            "unmatched_count": len(unmatched),
            "gap_count": len(gaps),
            "matched_factors": matched_names,
            "denied_factors": denied_names,
            "methods": methods,
        },
        "items": items,
        "gaps": gaps,
        "matched": [e for e in items if e["status"] == "matched"],
        "unmatched": unmatched,
    }


def match_checklist_to_factors(
    items: list[ChecklistItem] | list[ChecklistItemDump],
    *,
    inventory_path: Path | None = None,
    source_message: str | None = None,
    span_decisions: list[dict[str, Any]] | None = None,
) -> list[FactorMatch]:
    """Resolve every checklist row deterministically to a Factor match (or unmatched / gated).

    One :class:`FactorMatch` is returned per input item so session audit trails
    can see coverage gaps. Callers that need unique Factor names should use
    :func:`affirmed_factor_names`.
    """
    inv = str(inventory_path or DEFAULT_INVENTORY_PATH)
    factors = load_factor_names(inv)
    patterns = build_factor_patterns(inv)
    parsed: list[ChecklistItem] = []
    for row in items:
        if isinstance(row, ChecklistItem):
            parsed.append(row)
        else:
            parsed.append(ChecklistItem.model_validate(row))

    return [
        _match_item_to_factor(
            item,
            factors,
            patterns,
            source_message=source_message,
            span_decisions=span_decisions,
        )
        for item in parsed
    ]
