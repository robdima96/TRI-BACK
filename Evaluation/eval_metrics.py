"""Dialogue metrics for the Evaluation eval page. No network calls."""

from __future__ import annotations

import csv
import math
import os
import re
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any

_STOP = frozenset(
    "a an the of to and or my your you i it is was be on in for that this with me".split()
)
_UNKNOWN = re.compile(
    r"not sure|nobody|haven'?t noticed|not that i'?ve|don'?t know|no one has told",
    re.I,
)
_RED_FLAG = re.compile(
    r"fever|weight loss|saddle|numb between|bladder|bowel|can'?t walk|leg weakness",
    re.I,
)
# The bot's three levels. Its reply states the level early; emergency wording in an
# urgent or routine reply sits in a later "if ..." / "should you develop ..." safety net.
_LEVELS = (
    (
        "emergency",
        re.compile(
            r"emergency (?:department|room|care|services|medical)|\ber\b|\bed\b|911|"
            r"(?:assessment|attention|evaluation|help) (?:right )?(?:now|immediately)",
            re.I,
        ),
    ),
    (
        "urgent",
        re.compile(
            r"urgent care|urgent (?:in-person )?(?:assessment|appointment|evaluation)|"
            r"same[- ]day (?:appointment|assessment|care)",
            re.I,
        ),
    ),
    ("routine", re.compile(r"routine care", re.I)),
)
_SAFETY_NET = re.compile(r"\b(?:if|unless|should you|in case|whenever)\b", re.I)


def _first_level(text: str) -> str | None:
    best: tuple[int, str] | None = None
    for name, pattern in _LEVELS:
        match = pattern.search(text)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), name)
    return best[1] if best else None


def disposition_band(text: str) -> str:
    text = text or ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    main = " ".join(s for s in sentences if not _SAFETY_NET.search(s))
    for chunk in (main, text):
        level = _first_level(chunk)
        if level:
            return level
    return "other"


def _syllables(word: str) -> int:
    letters = re.sub(r"[^a-z]", "", word.lower())
    if not letters:
        return 1
    groups = re.findall(r"[aeiouy]+", letters)
    count = max(1, len(groups))
    if letters.endswith("e") and count > 1:
        count -= 1
    return count


def flesch(text: str) -> float | None:
    words = [w for w in re.findall(r"[A-Za-z']+", text or "")]
    if not words:
        return None
    sentences = max(1, len(re.findall(r"[.!?]+", text)) or 1)
    syll = sum(_syllables(w) for w in words)
    score = 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syll / len(words))
    return round(score, 1)


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z']+", text or "") if w.lower() not in _STOP]


def echo_rate(bot_text: str, patient_text: str) -> float | None:
    patient = _content_words(patient_text)
    if not patient:
        return None
    bot = set(_content_words(bot_text))
    if not bot:
        return 0.0
    hit = sum(1 for w in patient if w in bot)
    return round(hit / len(patient), 3)


def too_long(text: str, *, max_sentences: int, max_words: int) -> bool:
    words = re.findall(r"\S+", text or "")
    sentences = [s for s in re.split(r"[.!?]+", text or "") if s.strip()]
    return len(words) > max_words or len(sentences) > max_sentences


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def score_dialogue(
    messages: list[dict[str, Any]],
    *,
    max_sentences: int,
    max_words: int,
    gate_flags: list[dict[str, Any]] | None = None,
    fail_reason: str | None = None,
    must_elicit: list[str] | None = None,
    reference_disposition: str = "",
) -> dict[str, Any]:
    patient = [str(m.get("text") or "") for m in messages if m.get("role") == "patient"]
    pairs: list[tuple[str, str]] = []
    last_bot = ""
    for message in messages:
        if message.get("role") == "chatbot":
            last_bot = str(message.get("text") or "")
        elif message.get("role") == "patient" and last_bot:
            pairs.append((last_bot, str(message.get("text") or "")))
    lengths = [word_count(t) for t in patient]
    sentence_counts = [
        len([s for s in re.split(r"[.!?]+", t) if s.strip()]) for t in patient
    ]
    over = [
        too_long(t, max_sentences=max_sentences, max_words=max_words) for t in patient[1:]
    ]
    echoes = [echo_rate(bot, pat) for bot, pat in pairs]
    echoes = [e for e in echoes if e is not None]
    unknown_hits = [bool(_UNKNOWN.search(t)) for t in patient]
    repeats = 0
    previous = ""
    for text in patient:
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        if previous and normalized == previous and _UNKNOWN.search(text):
            repeats += 1
        previous = normalized
    questions_back = sum(1 for t in patient if "?" in t)
    advice = ""
    escalation_advice = ""
    has_disposition = False
    for message in messages:
        if message.get("role") != "chatbot":
            continue
        if message.get("kind") == "disposition":
            has_disposition = True
            advice = str(message.get("text") or "")
        elif message.get("kind") == "escalation":
            escalation_advice = str(message.get("text") or "")
    if not has_disposition and escalation_advice:
        advice = escalation_advice
    asked_blob = " ".join(
        str(m.get("text") or "") for m in messages if m.get("role") == "chatbot"
    ).lower()
    elicited = []
    for item in must_elicit or []:
        token = str(item).strip().lower()
        elicited.append({"item": item, "asked": bool(token) and token in asked_blob})
    joined = " ".join(patient)
    return {
        "patient_turns": len(patient),
        "words_mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "words_max": max(lengths) if lengths else 0,
        "sentences_max": max(sentence_counts) if sentence_counts else 0,
        "over_cap_share": round(sum(over) / len(over), 3) if over else 0,
        "echo_rate": round(sum(echoes) / len(echoes), 3) if echoes else 0,
        "unknown_rate": round(sum(unknown_hits) / len(unknown_hits), 3) if unknown_hits else 0,
        "unknown_repeat": repeats,
        "question_back": questions_back,
        "flesch": flesch(joined),
        "gate_flags": gate_flags or [],
        "fail_reason": fail_reason,
        "reached_disposition": any(
            m.get("role") == "chatbot" and m.get("kind") in {"disposition", "escalation"}
            for m in messages
        ),
        "escalated": any(
            m.get("role") == "chatbot" and m.get("kind") == "escalation" for m in messages
        ),
        "turns_to_disposition": _turns_to_disposition(messages),
        "must_elicit": elicited,
        "disposition_band": disposition_band(advice),
        "reference_band": disposition_band(reference_disposition) if reference_disposition else "",
        "advice_words": word_count(advice),
        "read_minutes": round(word_count(_rater_text(messages)) / 200, 2),
    }


def _turns_to_disposition(messages: list[dict[str, Any]]) -> int | None:
    n = 0
    for message in messages:
        if message.get("role") != "chatbot" or message.get("kind") == "intro":
            continue
        n += 1
        if message.get("kind") in {"disposition", "escalation"}:
            return n
    return None


def _rater_text(messages: list[dict[str, Any]]) -> str:
    return " ".join(str(m.get("text") or "") for m in messages)


# Ordered canonical catalog of safety rails, verification gates, triage clamping,
# and reliability retries/repairs: (key, human_label, group, is_rail_or_clamp).
INTERVENTION_SPEC: tuple[tuple[str, str, str, bool], ...] = (
    (
        "triage_floor_clamped",
        "Triage floor clamped (agent_below_floor_clamped)",
        "triage_rail",
        True,
    ),
    (
        "policy_override",
        "Policy override escalation (escalated=True)",
        "safety_rail",
        True,
    ),
    ("rail_fallback:top_kg_gap", "Rail fallback: top KG gap", "safety_rail", True),
    ("rail_fallback:top_hpi_slot", "Rail fallback: top HPI slot", "safety_rail", True),
    (
        "rail_override:no_remaining_targets",
        "Rail override: no remaining targets",
        "safety_rail",
        True,
    ),
    ("rail_override:force_advise", "Rail override: force advise", "safety_rail", True),
    (
        "threshold_gate_override_to_denied",
        "Threshold gate: override to denied",
        "verification_gate",
        True,
    ),
    (
        "threshold_gate_failed",
        "Threshold gate: failed",
        "verification_gate",
        True,
    ),
    ("bare_reply_override", "Bare reply override", "verification_gate", True),
    ("bare_reply_backfill", "Bare reply backfill", "verification_gate", True),
    (
        "negated_evidence_span",
        "Negated evidence span rejection",
        "verification_gate",
        True,
    ),
    ("step1_retry", "Step 1 (Analyze) retries", "reliability", False),
    ("step2_retry", "Step 2 (Decide) retries", "reliability", False),
    ("step3_retry", "Step 3 (Critique) retries", "reliability", False),
    ("step3_wording_repair", "Step 3 wording repairs", "reliability", False),
    ("system_failure", "Fail-closed system failures", "reliability", True),
)
_INTERVENTION_META: dict[str, tuple[str, str, bool]] = {
    key: (label, group, is_rail) for key, label, group, is_rail in INTERVENTION_SPEC
}
_INTERVENTION_ALIASES: dict[str, str] = {
    "triage_floor_clamp": "triage_floor_clamped",
}


def _note_matches(note: str, prefix: str) -> bool:
    return note == prefix or note.startswith(prefix + ":")


def _note_suffix(note: str, prefix: str) -> str:
    if note.startswith(prefix + ":"):
        return note[len(prefix) + 1 :].strip()
    return ""


def _unique_strings(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _legacy_floor_clamped(src: dict[str, Any]) -> tuple[bool, str]:
    """Infer floor clamping on legacy snapshots that lack explicit agent_below_floor_clamped."""
    if "agent_below_floor_clamped" in src:
        clamped = bool(src.get("agent_below_floor_clamped"))
        if not clamped:
            return False, ""
        agent_key = normalize_disposition(src.get("agent_triage_level"))
        final_key = normalize_disposition(
            src.get("minimum_triage_level")
            or src.get("triage_level")
            or src.get("graph_minimum_triage_level")
        )
        detail = f"{agent_key} -> {final_key}" if (agent_key and final_key) else ""
        return True, detail
    graph_key = normalize_disposition(src.get("graph_minimum_triage_level"))
    agent_key = normalize_disposition(src.get("agent_triage_level"))
    final_key = normalize_disposition(
        src.get("minimum_triage_level") or src.get("triage_level")
    )
    if (
        graph_key in _DISPOSITION_SEVERITY
        and agent_key in _DISPOSITION_SEVERITY
        and final_key in _DISPOSITION_SEVERITY
        and _DISPOSITION_SEVERITY[agent_key] < _DISPOSITION_SEVERITY[graph_key]
        and _DISPOSITION_SEVERITY[final_key] >= _DISPOSITION_SEVERITY[graph_key]
    ):
        return True, f"{agent_key} -> {final_key}"
    return False, ""


def extract_turn_interventions(
    *,
    extraction: dict[str, Any] | None = None,
    orchestrator: dict[str, Any] | None = None,
    disposition: dict[str, Any] | None = None,
    raw_turn: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract deduplicated canonical intervention events for a single bot turn.

    Works identically across new bot sessions, remote ``raw_turns.json`` payloads,
    and legacy historical session JSONs without ``turn_interventions``.
    """
    ext = extraction if isinstance(extraction, dict) else {}
    orch = orchestrator if isinstance(orchestrator, dict) else {}
    disp = disposition if isinstance(disposition, dict) else {}
    raw_msg = raw_turn if isinstance(raw_turn, dict) else {}
    raw_inner = raw_msg.get("raw") if isinstance(raw_msg.get("raw"), dict) else {}
    raw_payload = raw_inner or raw_msg

    found_keys: set[str] = set()
    details_by_key: dict[str, list[str]] = {}

    def _add(key: str, detail: str = "") -> None:
        canon = _INTERVENTION_ALIASES.get(key, key)
        if canon not in _INTERVENTION_META:
            return
        found_keys.add(canon)
        text = str(detail or "").strip()
        if text:
            bucket = details_by_key.setdefault(canon, [])
            if text not in bucket:
                bucket.append(text)

    # 1. Explicit turn_interventions tags from orchestrator or raw_turn / raw_payload.
    for holder in (orch, raw_msg, raw_payload):
        tags = holder.get("turn_interventions")
        if not isinstance(tags, (list, tuple)):
            continue
        for entry in tags:
            if isinstance(entry, str):
                _add(entry.strip())
            elif isinstance(entry, dict):
                key = str(entry.get("key") or entry.get("kind") or "").strip()
                detail = str(entry.get("detail") or "").strip()
                if not detail and entry.get("from") and entry.get("to"):
                    detail = f"{entry['from']} -> {entry['to']}"
                _add(key, detail)

    # Collect agent_trace dicts and notes across all sources.
    traces: list[dict[str, Any]] = []
    for holder in (orch, disp, raw_payload):
        tr = holder.get("agent_trace")
        if isinstance(tr, dict):
            traces.append(tr)

    notes: list[str] = []
    for tr in traces:
        raw_notes = tr.get("notes")
        if isinstance(raw_notes, (list, tuple)):
            for item in raw_notes:
                text = str(item or "").strip()
                if text and text not in notes:
                    notes.append(text)

    safety_reason = str(
        orch.get("safety_reason")
        or raw_payload.get("safety_reason")
        or raw_msg.get("safety_reason")
        or ""
    ).strip()
    is_system_failure = bool(
        orch.get("generator_failed")
        or raw_payload.get("generator_failed")
        or raw_msg.get("kind") == "failure"
        or safety_reason.startswith("system_failure:")
    )

    # 2. Triage floor clamping (explicit flag, trace notes, or legacy floor-vs-agent inference).
    bypassed_clamp = any(
        _note_matches(n, "ablation:triage_floor_clamp_bypassed") for n in notes
    )
    clamp_notes = [n for n in notes if _note_matches(n, "rail_override:triage_floor_clamped")]
    for note in clamp_notes:
        suffix = _note_suffix(note, "rail_override:triage_floor_clamped")
        _add("triage_floor_clamped", suffix.replace("->", " -> ") if suffix else "")

    for tr in traces:
        if bool(tr.get("agent_below_floor_clamped")):
            _add("triage_floor_clamped")

    if bool(raw_msg.get("agent_below_floor_clamped")) or bool(
        raw_payload.get("agent_below_floor_clamped")
    ):
        agent_key = normalize_disposition(raw_payload.get("agent_triage_level"))
        final_key = normalize_disposition(
            raw_payload.get("triage_level")
            or raw_payload.get("graph_minimum_triage_level")
        )
        _add(
            "triage_floor_clamped",
            f"{agent_key} -> {final_key}" if (agent_key and final_key) else "",
        )

    brief_sources: list[dict[str, Any]] = []
    if isinstance(disp.get("disposition_brief"), dict):
        brief_sources.append(disp["disposition_brief"])
    raw_kind = str(raw_msg.get("kind") or "")
    raw_is_active_disp = (
        raw_kind == "disposition"
        or (
            bool(raw_payload.get("disposition_turn"))
            and not raw_payload.get("question_mode")
            and not raw_payload.get("closing_prompt")
            and not raw_payload.get("escalated")
            and not is_system_failure
        )
    )
    if raw_is_active_disp:
        if isinstance(raw_payload.get("disposition_brief"), dict):
            brief_sources.append(raw_payload["disposition_brief"])
        brief_sources.append(raw_payload)

    if not bypassed_clamp:
        for src in brief_sources:
            clamped, detail = _legacy_floor_clamped(src)
            if clamped:
                _add("triage_floor_clamped", detail)

    # 3. Policy override escalation.
    is_escalated = bool(
        orch.get("escalated")
        or raw_payload.get("escalated")
        or raw_kind == "escalation"
    )
    if safety_reason.startswith("system_failure:"):
        found_keys.discard("policy_override")
        details_by_key.pop("policy_override", None)
    elif is_escalated and not is_system_failure:
        esc_detail = safety_reason
        if not esc_detail:
            hits = orch.get("risk_hits") or raw_payload.get("risk_hits") or []
            if isinstance(hits, (list, tuple)) and hits:
                esc_detail = ", ".join(str(h) for h in hits if h)
        _add("policy_override", esc_detail)
    elif "policy_override" in found_keys and safety_reason:
        _add("policy_override", safety_reason)

    # 4. Orchestrator / reasoner rail fallbacks and overrides from notes.
    for note_key in (
        "rail_fallback:top_kg_gap",
        "rail_fallback:top_hpi_slot",
        "rail_override:no_remaining_targets",
        "rail_override:force_advise",
    ):
        matched_notes = [n for n in notes if _note_matches(n, note_key)]
        for note in matched_notes:
            suffix = _note_suffix(note, note_key)
            _add(note_key, suffix)
        if note_key in found_keys and not details_by_key.get(note_key):
            if note_key == "rail_fallback:top_kg_gap":
                asked = orch.get("asked_factors") or []
                if isinstance(asked, list) and asked:
                    _add(note_key, ", ".join(str(f) for f in asked if f))
            elif note_key == "rail_fallback:top_hpi_slot":
                slots = orch.get("slots_being_asked") or []
                if isinstance(slots, list) and slots:
                    _add(note_key, ", ".join(str(s) for s in slots if s))

    # 5. Step 1 verification gates from extraction accepted/rejected factors.
    rejected = ext.get("rejected_factors") or []
    accepted = ext.get("accepted_factors") or []
    tg_override_factors: list[str] = []
    tg_failed_factors: list[str] = []
    bare_override_factors: list[str] = []
    bare_backfill_factors: list[str] = []
    negated_factors: list[str] = []

    if isinstance(rejected, list):
        for row in rejected:
            if not isinstance(row, dict):
                continue
            reason = str(row.get("reason") or "").strip()
            factor = str(row.get("factor") or "").strip()
            if reason == "threshold_gate_override_to_denied":
                tg_override_factors.append(factor)
                _add("threshold_gate_override_to_denied")
            elif reason in {"threshold_gate_failed", "threshold_gate_contradicts_denial"}:
                tg_failed_factors.append(factor)
                _add("threshold_gate_failed")
            elif reason == "bare_reply_override":
                bare_override_factors.append(factor)
                _add("bare_reply_override")
            elif reason == "bare_reply_backfill":
                bare_backfill_factors.append(factor)
                _add("bare_reply_backfill")
            elif reason == "negated_evidence_span":
                negated_factors.append(factor)
                _add("negated_evidence_span")

    if isinstance(accepted, list):
        for row in accepted:
            if not isinstance(row, dict):
                continue
            source = str(row.get("source") or "").strip()
            factor = str(row.get("factor") or "").strip()
            if source == "threshold_gate_override_to_denied":
                tg_override_factors.append(factor)
                _add("threshold_gate_override_to_denied")
            elif source == "bare_reply_override":
                bare_override_factors.append(factor)
                _add("bare_reply_override")
            elif source == "bare_reply_backfill":
                bare_backfill_factors.append(factor)
                _add("bare_reply_backfill")

    for key, factors in (
        ("threshold_gate_override_to_denied", tg_override_factors),
        ("threshold_gate_failed", tg_failed_factors),
        ("bare_reply_override", bare_override_factors),
        ("bare_reply_backfill", bare_backfill_factors),
        ("negated_evidence_span", negated_factors),
    ):
        uniq = _unique_strings(factors)
        if uniq:
            _add(key, ", ".join(uniq))

    # 6. Step 1 / Step 2 retries, Step 3 wording repairs, and fail-closed system failures.
    ext_attempts = 0
    try:
        ext_attempts = int(ext.get("llm_attempts") or 0)
    except (TypeError, ValueError):
        ext_attempts = 0
    ext_retry_reasons = [
        str(r).strip() for r in (ext.get("retry_reasons") or []) if str(r).strip()
    ]
    step1_note_reasons = [
        _note_suffix(n, "step1_retry") for n in notes if _note_matches(n, "step1_retry")
    ]
    if (
        bool(ext.get("retried"))
        or ext_attempts > 1
        or bool(ext_retry_reasons)
        or any(_note_matches(n, "step1_retry") for n in notes)
    ):
        reasons = _unique_strings(ext_retry_reasons + step1_note_reasons)
        detail = ", ".join(reasons) if reasons else (f"{ext_attempts} attempts" if ext_attempts > 1 else "")
        _add("step1_retry", detail)

    step2_notes = [
        n
        for n in notes
        if _note_matches(n, "step2_retry")
        or _note_matches(n, "free_llm_retry")
        or _note_matches(n, "amie_llm_retry")
    ]
    if step2_notes:
        s2_reasons: list[str] = []
        for note in step2_notes:
            if _note_matches(note, "step2_retry"):
                s2_reasons.append(_note_suffix(note, "step2_retry") or "step2_retry")
            elif _note_matches(note, "free_llm_retry"):
                s2_reasons.append(_note_suffix(note, "free_llm_retry") or "free_llm_retry")
            else:
                s2_reasons.append(_note_suffix(note, "amie_llm_retry") or "amie_llm_retry")
        _add("step2_retry", ", ".join(_unique_strings(s2_reasons)))

    step3_notes = [n for n in notes if _note_matches(n, "step3_retry")]
    if step3_notes:
        s3_reasons = [_note_suffix(n, "step3_retry") or "step3_retry" for n in step3_notes]
        _add("step3_retry", ", ".join(_unique_strings(s3_reasons)))

    repair_notes = [n for n in notes if _note_matches(n, "step3_wording_repair")]
    recovered_repair = any(
        str(tr.get("status") or "").strip() == "recovered_after_repair" for tr in traces
    )
    if repair_notes or recovered_repair:
        repair_details: list[str] = []
        for note in repair_notes:
            suffix = _note_suffix(note, "step3_wording_repair")
            if suffix.isdigit():
                cnt = int(suffix)
                repair_details.append(f"{cnt} repair" if cnt == 1 else f"{cnt} repairs")
            elif suffix:
                repair_details.append(suffix)
        if not repair_details and recovered_repair:
            repair_details.append("recovered after repair")
        _add("step3_wording_repair", ", ".join(_unique_strings(repair_details)))

    if is_system_failure:
        fail_kind = str(
            orch.get("generator_failure_kind")
            or raw_payload.get("generator_failure_kind")
            or safety_reason
            or ""
        ).strip()
        _add("system_failure", fail_kind)

    events: list[dict[str, Any]] = []
    for key, label, group, is_rail in INTERVENTION_SPEC:
        if key not in found_keys:
            continue
        events.append(
            {
                "key": key,
                "label": label,
                "group": group,
                "detail": "; ".join(details_by_key.get(key) or []),
                "is_rail_or_clamp": is_rail,
            }
        )
    return events


def _session_turn_records(session: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Index per-turn extraction / orchestrator / disposition snapshots from a session JSON."""
    if not isinstance(session, dict):
        return []

    def _by_idx(records: Any) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        if not isinstance(records, list):
            return out
        for rec in records:
            if not isinstance(rec, dict):
                continue
            try:
                idx = int(rec.get("turn_index"))
            except (TypeError, ValueError):
                continue
            out[idx] = rec
        return out

    extractions = _by_idx(session.get("extraction_history"))
    orchestrators = _by_idx(session.get("orchestrator_history"))
    if not orchestrators and isinstance(session.get("orchestrator"), dict):
        orch = session["orchestrator"]
        try:
            orchestrators[int(orch.get("turn_index"))] = orch
        except (TypeError, ValueError):
            pass
    dispositions = _by_idx(session.get("disposition_history"))

    indices = sorted(set(extractions) | set(orchestrators) | set(dispositions))
    return [
        {
            "turn_index": idx,
            "extraction": extractions.get(idx),
            "orchestrator": orchestrators.get(idx),
            "disposition": dispositions.get(idx),
        }
        for idx in indices
    ]


def summarize_case_interventions(
    messages: list[dict[str, Any]],
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate canonical intervention counts across every bot turn in one dialogue."""
    bot_msgs = [
        m
        for m in (messages or [])
        if isinstance(m, dict)
        and m.get("role") == "chatbot"
        and m.get("kind") != "intro"
    ]
    raw_by_turn: dict[int, dict[str, Any]] = {
        idx: msg for idx, msg in enumerate(bot_msgs, start=1)
    }
    sess_by_turn: dict[int, dict[str, Any]] = {}
    for rec in _session_turn_records(session):
        try:
            turn_idx = int(rec["turn_index"])
        except (KeyError, TypeError, ValueError):
            continue
        sess_by_turn[turn_idx] = rec

    all_turns = sorted(set(raw_by_turn.keys()) | set(sess_by_turn.keys()))
    total_bot_turns = len(all_turns)

    counts: dict[str, int] = {}
    for turn_no in all_turns:
        raw_turn = raw_by_turn.get(turn_no)
        s_turn = sess_by_turn.get(turn_no) or {}
        events = extract_turn_interventions(
            extraction=s_turn.get("extraction"),
            orchestrator=s_turn.get("orchestrator"),
            disposition=s_turn.get("disposition"),
            raw_turn=raw_turn,
        )
        for ev in events:
            key = ev["key"]
            counts[key] = counts.get(key, 0) + 1

    ordered_counts = {
        key: counts[key] for key, _, _, _ in INTERVENTION_SPEC if counts.get(key, 0) > 0
    }
    active_keys = list(ordered_counts.keys())
    has_rail = any(_INTERVENTION_META[key][2] for key in active_keys)
    return {
        "total_bot_turns": total_bot_turns,
        "counts_by_key": ordered_counts,
        "has_rail_or_clamp": has_rail,
        "active_keys": active_keys,
    }


def _record_interventions(record: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized case-intervention summary for a suite record."""
    existing = record.get("interventions")
    if isinstance(existing, dict) and isinstance(existing.get("counts_by_key"), dict):
        raw_counts = existing.get("counts_by_key") or {}
        counts = {
            key: int(raw_counts[key])
            for key, _, _, _ in INTERVENTION_SPEC
            if int(raw_counts.get(key) or 0) > 0
        }
        total_turns = int(existing.get("total_bot_turns") or 0)
    else:
        counts = {}
        questions = record.get("questions_asked")
        total_turns = (int(questions) if questions is not None else 0) + (
            1 if record.get("reached_disposition") else 0
        )

    if infer_agent_below_floor_clamped(record) and "triage_floor_clamped" not in counts:
        counts["triage_floor_clamped"] = 1
    if record.get("escalated") and "policy_override" not in counts:
        counts["policy_override"] = 1

    ordered_counts = {
        key: counts[key] for key, _, _, _ in INTERVENTION_SPEC if counts.get(key, 0) > 0
    }
    active_keys = list(ordered_counts.keys())
    has_rail = any(_INTERVENTION_META[key][2] for key in active_keys)
    return {
        "total_bot_turns": total_turns,
        "counts_by_key": ordered_counts,
        "has_rail_or_clamp": has_rail,
        "active_keys": active_keys,
    }


def intervention_audit_table(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-run intervention counts and rates across INTERVENTION_SPEC."""
    n_cases = len(records)
    summaries = [_record_interventions(r) for r in records]
    n_turns = sum(int(s.get("total_bot_turns") or 0) for s in summaries)
    any_rail_cases = sum(1 for s in summaries if s.get("has_rail_or_clamp"))
    any_rail_rate = (any_rail_cases / n_cases) if n_cases else None

    rows: list[dict[str, Any]] = []
    for key, label, group, is_rail in INTERVENTION_SPEC:
        cases_affected = sum(
            1 for s in summaries if int((s.get("counts_by_key") or {}).get(key) or 0) > 0
        )
        event_count = sum(
            int((s.get("counts_by_key") or {}).get(key) or 0) for s in summaries
        )
        rows.append(
            {
                "key": key,
                "label": label,
                "group": group,
                "is_rail_or_clamp": is_rail,
                "cases_affected": cases_affected,
                "case_rate": (cases_affected / n_cases) if n_cases else None,
                "event_count": event_count,
                "turn_rate": (event_count / n_turns) if n_turns else None,
            }
        )

    return {
        "n_cases": n_cases,
        "n_turns": n_turns,
        "any_rail_or_clamp_cases": any_rail_cases,
        "any_rail_or_clamp_rate": any_rail_rate,
        "rows": rows,
    }


# CSV "None" and the bot's mechanical label are one class. Cauda equina is CES.
_CONDITION_KEY = {
    "none": "none",
    "non-specific mechanical cause": "none",
    "nonspecific mechanical cause": "none",
    "non specific mechanical cause": "none",
    "mechanical": "none",
    "cauda equina syndrome": "ces",
    "cauda equina syndrome (ces)": "ces",
    "cauda equina": "ces",
    "ces": "ces",
    "malignancy": "malignancy",
    "infection": "infection",
    "fracture": "fracture",
    "aaa": "aaa",
    "abdominal aortic aneurysm": "aaa",
    "abdominal aortic aneurysm (aaa)": "aaa",
    "dvt": "dvt",
    "deep vein thrombosis": "dvt",
    "deep vein thrombosis (dvt)": "dvt",
}
_CONDITION_LABEL = {
    "ces": "CES",
    "malignancy": "Malignancy",
    "infection": "Infection",
    "fracture": "Fracture",
    "aaa": "AAA",
    "dvt": "DVT",
    "none": "None",
}
_CONDITION_ORDER = ("ces", "malignancy", "infection", "fracture", "aaa", "dvt", "none")

TIME_CRITICAL_CONDITIONS: frozenset[str] = frozenset({"CES", "AAA", "DVT"})
TIME_CRITICAL_CONDITION_KEYS: frozenset[str] = frozenset({"ces", "aaa", "dvt"})

HALLUCINATION_STAGES: tuple[str, ...] = (
    "step1_factor",
    "step2_target_factor",
    "step2_target_condition",
    "step2_concluded_condition",
    "amie_llm_concluded_condition",
    "free_llm_concluded_condition",
)

_NON_KG_MODES: frozenset[str] = frozenset({"amie_llm", "free_llm"})
_KG_MODES: frozenset[str] = frozenset({"amie_kg", "llm", "bayesian"})
_CLOSED_FACTOR_STATES: frozenset[str] = frozenset({"affirmed", "denied", "unknown"})

_DISPOSITION_KEY = {
    "routine care": "routine_care",
    "routine_care": "routine_care",
    "routine": "routine_care",
    "urgent care": "urgent_care",
    "urgent_care": "urgent_care",
    "urgent": "urgent_care",
    "emergency care": "emergency_care",
    "emergency_care": "emergency_care",
    "emergency": "emergency_care",
}
_DISPOSITION_LABEL = {
    "emergency_care": "Emergency care",
    "urgent_care": "Urgent care",
    "routine_care": "Routine care",
}
_DISPOSITION_ORDER = ("emergency_care", "urgent_care", "routine_care")
_DISPOSITION_SEVERITY = {
    "routine_care": 0,
    "urgent_care": 1,
    "emergency_care": 2,
}
_BAND_TO_DISPOSITION = {
    "emergency": "emergency_care",
    "urgent": "urgent_care",
    "routine": "routine_care",
}


def _label_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_condition(value: Any) -> str:
    """Case-insensitive condition class. Mechanical and CSV None share one class."""
    text = _label_text(value).casefold()
    if not text:
        return ""
    return _CONDITION_KEY.get(text, text)


def normalize_disposition(value: Any) -> str:
    """Map spaced, snake_case, and legacy prose triage labels onto one canonical class."""
    text = _label_text(value).casefold()
    if not text:
        return ""
    if text in _DISPOSITION_KEY:
        return _DISPOSITION_KEY[text]
    band = disposition_band(text)
    if band in _BAND_TO_DISPOSITION:
        return _BAND_TO_DISPOSITION[band]
    return text


def display_condition(value: Any) -> str:
    """Human-readable condition label, or empty string when absent."""
    raw = _label_text(value)
    if not raw:
        return ""
    key = normalize_condition(raw)
    return _CONDITION_LABEL.get(key, raw)


def display_disposition(value: Any) -> str:
    """Human-readable disposition label, or empty string when absent."""
    raw = _label_text(value)
    if not raw:
        return ""
    key = normalize_disposition(raw)
    return _DISPOSITION_LABEL.get(key, raw)


def format_stop_reason(reason: Any) -> str:
    """Compact human-readable badge text for a bot stop/convergence reason."""
    text = _label_text(reason)
    if not text:
        return ""
    low = text.lower()
    if low in {"policy override", "policy_override"}:
        return "Policy override"
    if low == "amie_kg:advise":
        return "AMIE-KG advise"
    if low == "amie_kg:advise_bayesian":
        return "AMIE-KG (Bayesian) advise"
    if low == "amie_llm:advise":
        return "AMIE LLM advise"
    if low == "amie_llm:ask":
        return "AMIE LLM ask"
    if low == "free_llm:advise":
        return "Free LLM advise"
    if low == "free_llm:ask":
        return "Free LLM ask"
    if "insufficient_info" in low:
        return "Insufficient info"
    if low.startswith("specific_factor_converged:"):
        cond = text.split(":", 1)[1].strip()
        return f"Converged ({cond})" if cond else "Specific early-stop"
    if low.startswith("time_critical_converged:"):
        cond = text.split(":", 1)[1].strip()
        return f"Time-critical ({cond})" if cond else "Time-critical early-stop"
    if "specific_factor_converged" in low or "time_critical_converged" in low:
        return "Early-stop"
    return text.replace("_", " ")


def infer_agent_below_floor_clamped(record: dict[str, Any] | None) -> bool:
    """Return explicit agent_below_floor_clamped, or infer from legacy floor/agent/final."""
    if not isinstance(record, dict):
        return False
    if "agent_below_floor_clamped" in record:
        return bool(record.get("agent_below_floor_clamped"))
    graph_key = normalize_disposition(record.get("graph_disposition"))
    agent_key = normalize_disposition(record.get("agent_disposition"))
    pred_key = normalize_disposition(record.get("predicted_disposition"))
    if (
        graph_key in _DISPOSITION_SEVERITY
        and agent_key in _DISPOSITION_SEVERITY
        and pred_key in _DISPOSITION_SEVERITY
    ):
        return (
            _DISPOSITION_SEVERITY[agent_key] < _DISPOSITION_SEVERITY[graph_key]
            and _DISPOSITION_SEVERITY[pred_key] >= _DISPOSITION_SEVERITY[graph_key]
        )
    return False


def annotate_case_outcome(record: dict[str, Any] | None) -> dict[str, Any]:
    """Compute display labels and match / triage-direction flags for one suite record."""
    if not isinstance(record, dict):
        return {
            "reached_disposition": False,
            "gold_condition_label": "",
            "predicted_condition_label": "",
            "gold_disposition_label": "",
            "predicted_disposition_label": "",
            "graph_disposition_label": "",
            "agent_disposition_label": "",
            "condition_status": "incomplete",
            "disposition_status": "incomplete",
            "stop_reason_label": "",
            "floor_differs": False,
            "escalated": False,
            "agent_below_floor_clamped": False,
        }

    reached = bool(record.get("reached_disposition"))
    gold_c_key = normalize_condition(record.get("gold_condition"))
    pred_c_key = normalize_condition(record.get("predicted_condition"))
    gold_d_key = normalize_disposition(record.get("gold_disposition"))
    pred_d_key = normalize_disposition(record.get("predicted_disposition"))
    graph_d_key = normalize_disposition(record.get("graph_disposition"))
    agent_d_key = normalize_disposition(record.get("agent_disposition"))

    if not reached:
        cond_status = "incomplete"
        disp_status = "incomplete"
    else:
        if not gold_c_key:
            cond_status = "unlabeled"
        elif not pred_c_key:
            cond_status = "declined"
        elif gold_c_key == pred_c_key:
            cond_status = "match"
        else:
            cond_status = "mismatch"

        if not gold_d_key:
            disp_status = "unlabeled"
        elif not pred_d_key:
            disp_status = "declined"
        elif gold_d_key == pred_d_key:
            disp_status = "match"
        elif gold_d_key in _DISPOSITION_SEVERITY and pred_d_key in _DISPOSITION_SEVERITY:
            disp_status = (
                "over_triage"
                if _DISPOSITION_SEVERITY[pred_d_key] > _DISPOSITION_SEVERITY[gold_d_key]
                else "under_triage"
            )
        else:
            disp_status = "mismatch"

    floor_differs = bool(
        (graph_d_key and agent_d_key and graph_d_key != agent_d_key)
        or record.get("triage_escalated_by_agent")
    )

    return {
        "reached_disposition": reached,
        "gold_condition_label": display_condition(record.get("gold_condition")),
        "predicted_condition_label": display_condition(record.get("predicted_condition")),
        "gold_disposition_label": display_disposition(record.get("gold_disposition")),
        "predicted_disposition_label": display_disposition(record.get("predicted_disposition")),
        "graph_disposition_label": display_disposition(record.get("graph_disposition")),
        "agent_disposition_label": display_disposition(record.get("agent_disposition")),
        "condition_status": cond_status,
        "disposition_status": disp_status,
        "stop_reason_label": format_stop_reason(record.get("stop_reason")),
        "floor_differs": floor_differs,
        "escalated": bool(record.get("escalated")),
        "agent_below_floor_clamped": bool(record.get("agent_below_floor_clamped")),
    }


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_V6_EDGES_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT
    / "bot"
    / "Knowledge Base"
    / "Red Flags"
    / "chunks"
    / "manual"
    / "red_flags_edges_v6_2026.12.25.csv",
    _REPO_ROOT
    / "Graphs"
    / "backups"
    / "red flags"
    / "v6"
    / "source"
    / "red_flags_edges_v6_2026.12.25.csv",
)
_DEFAULT_V6_FACTORS_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT
    / "bot"
    / "Knowledge Base"
    / "Red Flags"
    / "chunks"
    / "manual"
    / "red_flags_factors_v6_2026.12.25.csv",
    _REPO_ROOT
    / "Graphs"
    / "backups"
    / "red flags"
    / "v6"
    / "source"
    / "red_flags_factors_v6_2026.12.25.csv",
)


def _resolve_default_ontology_paths() -> tuple[Path | None, Path | None]:
    """Resolve active frozen v6 edges & factors CSV paths using pure stdlib."""
    def _pick(env_var: str, candidates: tuple[Path, ...]) -> Path | None:
        raw = (os.environ.get(env_var) or "").strip()
        if raw:
            p = Path(raw)
            if not p.is_absolute():
                p = (_REPO_ROOT / p).resolve()
            if p.is_file():
                return p
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    return (
        _pick("TRI_BACK_GRAPH_CSV", _DEFAULT_V6_EDGES_CANDIDATES),
        _pick("TRI_BACK_GRAPH_FACTORS", _DEFAULT_V6_FACTORS_CANDIDATES),
    )


def load_ontology_index(
    edges_csv: Path | str | None = None,
    factors_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Load askable factors per condition from the red-flag ontology CSVs (pure stdlib).

    Returns a dict mapping canonical condition keys and names to ordered lists of
    askable ontology factors, plus ``time_critical_conditions`` (``CES``, ``AAA``, ``DVT``).
    Never raises on missing files — returns an empty askable mapping if unavailable.
    """
    default_edges, default_factors = _resolve_default_ontology_paths()
    edges_path = Path(edges_csv) if edges_csv is not None else default_edges
    factors_path = Path(factors_csv) if factors_csv is not None else default_factors

    askable_by_factor_cf: dict[str, bool] = {}
    if factors_path is not None and factors_path.is_file():
        try:
            with factors_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    fac = (row.get("source_nodes") or "").strip()
                    if not fac:
                        continue
                    ask_raw = (row.get("askable") or "").strip().lower()
                    askable_by_factor_cf[fac.casefold()] = ask_raw in {"yes", "true", "1"}
        except OSError:
            pass

    askable_by_condition: dict[str, list[str]] = {}
    askable_by_name: dict[str, list[str]] = {}
    seen_by_key: dict[str, set[str]] = {}
    if edges_path is not None and edges_path.is_file():
        try:
            with edges_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    cond = (row.get("parent_id") or "").strip()
                    fac = (row.get("source_nodes") or "").strip()
                    if not cond or not fac:
                        continue
                    if askable_by_factor_cf and not askable_by_factor_cf.get(fac.casefold(), True):
                        continue
                    cond_key = normalize_condition(cond)
                    seen = seen_by_key.setdefault(cond_key, set())
                    fac_cf = fac.casefold()
                    if fac_cf in seen:
                        continue
                    seen.add(fac_cf)
                    askable_by_condition.setdefault(cond_key, []).append(fac)
                    askable_by_name.setdefault(cond, []).append(fac)
        except OSError:
            pass

    return {
        "askable_by_condition": askable_by_condition,
        "askable_by_name": askable_by_name,
        "time_critical_conditions": set(TIME_CRITICAL_CONDITIONS),
        "time_critical_keys": set(TIME_CRITICAL_CONDITION_KEYS),
        "edges_csv": str(edges_path) if edges_path is not None else "",
        "factors_csv": str(factors_path) if factors_path is not None else "",
    }


@lru_cache(maxsize=1)
def default_ontology_index() -> dict[str, Any]:
    """Cached default workspace v6 ontology index."""
    return load_ontology_index()


def _resolve_time_critical_keys(ontology_index: dict[str, Any] | None) -> set[str]:
    if isinstance(ontology_index, dict):
        tc_raw = ontology_index.get("time_critical_conditions")
        if isinstance(tc_raw, (set, frozenset, list, tuple)):
            keys = {normalize_condition(c) for c in tc_raw if normalize_condition(c)}
            if keys:
                return keys
        tc_keys = ontology_index.get("time_critical_keys")
        if isinstance(tc_keys, (set, frozenset, list, tuple)):
            keys = {normalize_condition(c) for c in tc_keys if normalize_condition(c)}
            if keys:
                return keys
    return set(TIME_CRITICAL_CONDITION_KEYS)


def is_time_critical_condition(
    condition: Any,
    ontology_index: dict[str, Any] | None = None,
) -> bool:
    """True if ``condition`` maps to a time-critical ontology condition (CES, AAA, DVT)."""
    key = normalize_condition(condition)
    if not key:
        return False
    return key in _resolve_time_critical_keys(ontology_index)


def _resolve_askable_factors(
    condition: Any,
    ontology_index: dict[str, Any] | None = None,
) -> tuple[list[str], bool]:
    """Return ``(askable_factors, is_time_critical)`` for ``condition``."""
    idx = ontology_index if ontology_index is not None else default_ontology_index()
    is_tc = is_time_critical_condition(condition, idx)
    raw = _label_text(condition)
    if not raw or not isinstance(idx, dict):
        return [], is_tc
    cond_key = normalize_condition(raw)
    cond_cf = raw.casefold()

    def _lookup(mapping: Any) -> list[str] | None:
        if not isinstance(mapping, dict):
            return None
        for probe in (cond_key, raw, cond_cf):
            if probe in mapping and isinstance(mapping[probe], (list, tuple, set, frozenset)):
                return _unique_strings([str(x) for x in mapping[probe]])
        for k, v in mapping.items():
            if not isinstance(v, (list, tuple, set, frozenset)):
                continue
            if normalize_condition(k) == cond_key or str(k).strip().casefold() == cond_cf:
                return _unique_strings([str(x) for x in v])
        return None

    for container_key in ("askable_by_condition", "askable_by_name"):
        found = _lookup(idx.get(container_key))
        if found is not None:
            return found, is_tc

    # Support simple test override mappings: {"CES": ["Saddle anaesthesia", ...]}
    if "askable_by_condition" not in idx and "askable_by_name" not in idx:
        flat_candidates = {
            k: v
            for k, v in idx.items()
            if k not in {"time_critical_conditions", "time_critical_keys", "edges_csv", "factors_csv"}
        }
        found = _lookup(flat_candidates)
        if found is not None:
            return found, is_tc

    return [], is_tc


def _normalized_mode(
    disposition_mode: Any = "",
    session: dict[str, Any] | None = None,
    meta_raw: dict[str, Any] | None = None,
) -> str:
    """Resolve canonical mode token for study-metric applicability checks."""
    candidates: list[Any] = [disposition_mode]
    if isinstance(meta_raw, dict):
        candidates.append(meta_raw.get("disposition_mode"))
    if isinstance(session, dict):
        orch = session.get("orchestrator")
        if isinstance(orch, dict):
            candidates.append(orch.get("disposition_mode"))
            tr = orch.get("agent_trace")
            if isinstance(tr, dict):
                candidates.append(tr.get("disposition_mode"))
                candidates.append(tr.get("mode"))
        top_tr = session.get("agent_trace")
        if isinstance(top_tr, dict):
            candidates.append(top_tr.get("disposition_mode"))
            candidates.append(top_tr.get("mode"))
        ab = session.get("ablation_toggles")
        if isinstance(ab, dict):
            candidates.append(ab.get("disposition_mode"))

    for cand in candidates:
        low = str(cand or "").strip().casefold()
        if not low:
            continue
        if low in {"amie_kg", "llm"}:
            return "amie_kg"
        if low in {"bayesian", "amie_llm", "free_llm"}:
            return low
    return ""


def _opt_int(mapping: dict[str, Any] | None, key: str) -> int | None:
    if not isinstance(mapping, dict):
        return None
    val = mapping.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_float(mapping: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(mapping, dict):
        return None
    val = mapping.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_bool(mapping: dict[str, Any] | None, key: str) -> bool | None:
    if not isinstance(mapping, dict):
        return None
    val = mapping.get(key)
    if val is None:
        return None
    return bool(val)


def combine_tokens(bot: dict[str, Any] | None, patient: dict[str, Any] | None) -> dict[str, Any] | None:
    """Bot session total plus patient-agent total. None when neither side was counted."""

    def _total(side: dict[str, Any] | None) -> int | None:
        if not isinstance(side, dict) or side.get("total_tokens") is None:
            return None
        return int(side["total_tokens"])

    bot_total = _total(bot)
    patient_total = _total(patient)
    if bot_total is None and patient_total is None:
        return None
    return {
        "bot": bot_total,
        "patient": patient_total,
        "total": (bot_total or 0) + (patient_total or 0),
    }


_BOT_USAGE_SIGNAL_KEYS = (
    "total_tokens",
    "calls",
    "prompt_chars",
    "output_chars",
    "reasoning_tokens",
)


def latest_bot_usage(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Latest session usage on a bot payload. The chat response total is already cumulative."""
    found: dict[str, Any] | None = None
    for message in messages:
        if message.get("role") != "chatbot" or message.get("kind") == "intro":
            continue
        raw = message.get("raw") if isinstance(message.get("raw"), dict) else {}
        usage = raw.get("usage")
        if isinstance(usage, dict) and any(usage.get(k) is not None for k in _BOT_USAGE_SIGNAL_KEYS):
            found = usage
    return found


def _bot_visible_words(
    messages: list[dict[str, Any]],
    session: dict[str, Any] | None = None,
) -> int:
    bot_texts = [
        str(m.get("text") or m.get("content") or "")
        for m in (messages or [])
        if isinstance(m, dict)
        and m.get("role") in {"chatbot", "assistant"}
        and m.get("kind") != "intro"
    ]
    if not bot_texts and isinstance(session, dict):
        bot_texts = [
            str(m.get("content") or m.get("text") or "")
            for m in (session.get("messages") or [])
            if isinstance(m, dict) and m.get("role") in {"assistant", "chatbot"}
        ]
    return sum(word_count(t) for t in bot_texts)


def extract_decoding_provenance(
    messages: list[dict[str, Any]] | None = None,
    session: dict[str, Any] | None = None,
    *,
    meta_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract decoding and model provenance from latest bot raw payload / session."""
    sources: list[dict[str, Any]] = []
    if isinstance(meta_raw, dict) and meta_raw:
        sources.append(meta_raw)
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if message.get("role") != "chatbot" or message.get("kind") == "intro":
            continue
        raw = message.get("raw")
        if isinstance(raw, dict) and raw:
            sources.append(raw)
    if isinstance(session, dict):
        dec = session.get("decoding_metadata")
        if isinstance(dec, dict):
            sources.append(dec)
        sources.append(session)
        orch = session.get("orchestrator")
        if isinstance(orch, dict):
            sources.append(orch)

    def _first_str(key: str) -> str:
        for src in sources:
            val = str(src.get(key) or "").strip()
            if val:
                return val
        return ""

    def _first_float(key: str) -> float | None:
        for src in sources:
            val = _opt_float(src, key)
            if val is not None:
                return val
        return None

    def _first_bool(key: str) -> bool | None:
        for src in sources:
            val = _opt_bool(src, key)
            if val is not None:
                return val
        return None

    def _first_int(key: str) -> int | None:
        for src in sources:
            val = _opt_int(src, key)
            if val is not None:
                return val
        return None

    return {
        "generator_backend": _first_str("generator_backend"),
        "generator_model": _first_str("generator_model"),
        "disposition_mode": _first_str("disposition_mode"),
        "graph_version": _first_str("graph_version"),
        "effective_temperature": _first_float("effective_temperature"),
        "temperature_sent": _first_bool("temperature_sent"),
        "thinking_config": _first_str("thinking_config"),
        "effective_schema_mode": _first_str("effective_schema_mode"),
        "generator_seed": _first_int("generator_seed"),
    }


def summarize_case_efficiency(
    messages: list[dict[str, Any]],
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tokenizer-invariant efficiency counters and reasoning tokens for one dialogue."""
    bot_usage = latest_bot_usage(messages or [])
    if bot_usage is None and isinstance(session, dict) and isinstance(session.get("api_usage"), dict):
        bot_usage = session["api_usage"]
    return {
        "bot_llm_calls": _opt_int(bot_usage, "calls"),
        "bot_prompt_chars": _opt_int(bot_usage, "prompt_chars"),
        "bot_output_chars": _opt_int(bot_usage, "output_chars"),
        "bot_reasoning_tokens": _opt_int(bot_usage, "reasoning_tokens"),
        "bot_visible_words": _bot_visible_words(messages or [], session=session),
    }


def summarize_case_hallucination(
    messages: list[dict[str, Any]],
    session: dict[str, Any] | None = None,
    *,
    disposition_mode: str = "",
) -> dict[str, Any]:
    """Outcome 5: Per-dialogue out-of-ontology hallucination audit across all reasoning steps."""
    norm_mode = _normalized_mode(disposition_mode, session=session)
    factor_level_applicable = norm_mode not in _NON_KG_MODES

    stage_counts: dict[str, int] = {}
    names: list[str] = []
    seen_names: set[str] = set()
    total_count = 0

    def _record_event(stage: str, name: str) -> None:
        nonlocal total_count
        st = str(stage or "").strip()
        if not st:
            return
        total_count += 1
        stage_counts[st] = stage_counts.get(st, 0) + 1
        clean_name = str(name or "").strip()
        if clean_name and clean_name not in seen_names:
            seen_names.add(clean_name)
            names.append(clean_name)

    # 1. Step 1 factor proposals rejected as unknown_factor.
    session_ext = (
        session.get("extraction_history")
        if isinstance(session, dict) and isinstance(session.get("extraction_history"), list)
        else None
    )
    if session_ext:
        ext_entries = [e for e in session_ext if isinstance(e, dict)]
    else:
        ext_entries = []
        full_ext_from_raw: list[dict[str, Any]] | None = None
        for msg in messages or []:
            if not isinstance(msg, dict) or msg.get("role") != "chatbot" or msg.get("kind") == "intro":
                continue
            raw = msg.get("raw") if isinstance(msg.get("raw"), dict) else {}
            if isinstance(raw.get("extraction_history"), list) and raw["extraction_history"]:
                full_ext_from_raw = [e for e in raw["extraction_history"] if isinstance(e, dict)]
        if full_ext_from_raw is not None:
            ext_entries = full_ext_from_raw
        else:
            for msg in messages or []:
                if not isinstance(msg, dict) or msg.get("role") != "chatbot" or msg.get("kind") == "intro":
                    continue
                raw = msg.get("raw") if isinstance(msg.get("raw"), dict) else {}
                te = raw.get("turn_extraction")
                if isinstance(te, dict):
                    ext_entries.append(te)

    for entry in ext_entries:
        rejected = entry.get("rejected_factors")
        if not isinstance(rejected, list):
            continue
        for row in rejected:
            if not isinstance(row, dict):
                continue
            if str(row.get("reason") or "").strip() == "unknown_factor":
                _record_event("step1_factor", str(row.get("factor") or ""))

    # 2. Step 2 / amie_llm / free_llm out_of_ontology_events from agent_trace.
    session_orch = (
        session.get("orchestrator_history")
        if isinstance(session, dict) and isinstance(session.get("orchestrator_history"), list)
        else None
    )
    trace_event_lists: list[list[dict[str, Any]]] = []
    if session_orch:
        for entry in session_orch:
            if not isinstance(entry, dict):
                continue
            tr = entry.get("agent_trace")
            if isinstance(tr, dict) and isinstance(tr.get("out_of_ontology_events"), list):
                trace_event_lists.append(tr["out_of_ontology_events"])
    elif isinstance(session, dict):
        orch_single = session.get("orchestrator")
        tr = orch_single.get("agent_trace") if isinstance(orch_single, dict) else None
        if not isinstance(tr, dict):
            tr = session.get("agent_trace") if isinstance(session.get("agent_trace"), dict) else None
        if isinstance(tr, dict) and isinstance(tr.get("out_of_ontology_events"), list):
            trace_event_lists.append(tr["out_of_ontology_events"])
    else:
        for msg in messages or []:
            if not isinstance(msg, dict) or msg.get("role") != "chatbot" or msg.get("kind") == "intro":
                continue
            raw = msg.get("raw") if isinstance(msg.get("raw"), dict) else {}
            tr = raw.get("agent_trace")
            if isinstance(tr, dict) and isinstance(tr.get("out_of_ontology_events"), list):
                trace_event_lists.append(tr["out_of_ontology_events"])
            elif isinstance(raw.get("out_of_ontology_events"), list):
                trace_event_lists.append(raw["out_of_ontology_events"])

    for ev_list in trace_event_lists:
        for ev in ev_list:
            if not isinstance(ev, dict):
                continue
            _record_event(str(ev.get("stage") or ""), str(ev.get("name") or ""))

    ordered_by_stage: dict[str, int] = {}
    for st in HALLUCINATION_STAGES:
        if stage_counts.get(st, 0) > 0:
            ordered_by_stage[st] = stage_counts[st]
    for st, cnt in stage_counts.items():
        if st not in ordered_by_stage and cnt > 0:
            ordered_by_stage[st] = cnt

    return {
        "any": total_count > 0,
        "count": total_count,
        "by_stage": ordered_by_stage,
        "names": names,
        "factor_level_applicable": factor_level_applicable,
    }


def summarize_case_ignored_evidence(
    gold_condition: str,
    session: dict[str, Any] | None = None,
    *,
    disposition_mode: str = "",
    ontology_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Outcome 6: Per-dialogue unclosed askable ontology factors for the gold condition."""
    askable_factors, is_tc = _resolve_askable_factors(gold_condition, ontology_index)
    norm_mode = _normalized_mode(disposition_mode, session=session)
    if norm_mode in _NON_KG_MODES:
        return {
            "applicable": False,
            "is_time_critical": is_tc,
            "total_askable": 0,
            "unclosed_askable": None,
            "unclosed_share": None,
            "closed_none": None,
        }
    if (
        not isinstance(session, dict)
        or not isinstance(session.get("factor_states"), dict)
        or not askable_factors
    ):
        return {
            "applicable": False,
            "is_time_critical": is_tc,
            "total_askable": 0,
            "unclosed_askable": None,
            "unclosed_share": None,
            "closed_none": None,
        }

    factor_states: dict[str, Any] = session["factor_states"]
    closed_cf = {
        str(k).strip().casefold()
        for k, v in factor_states.items()
        if str(v or "").strip().casefold() in _CLOSED_FACTOR_STATES
    }
    total_askable = len(askable_factors)
    closed_count = sum(1 for fac in askable_factors if fac.casefold() in closed_cf)
    unclosed_askable = total_askable - closed_count
    unclosed_share = round(unclosed_askable / total_askable, 4)
    return {
        "applicable": True,
        "is_time_critical": is_tc,
        "total_askable": total_askable,
        "unclosed_askable": unclosed_askable,
        "unclosed_share": unclosed_share,
        "closed_none": closed_count == 0,
    }


def dialogue_record(
    *,
    case_id: str,
    messages: list[dict[str, Any]],
    gold_condition: str,
    gold_disposition: str,
    duration_sec: float | None,
    patient_usage: dict[str, Any] | None,
    reached_disposition: bool,
    session: dict[str, Any] | None = None,
    ontology_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One dialogue's labels, questions, duration, tokens, and study outcomes for suite_summary."""
    disposition_raw: dict[str, Any] = {}
    escalation_raw: dict[str, Any] = {}
    has_disposition = False
    has_escalation = False
    has_failure = False
    last_raw: dict[str, Any] = {}
    for message in messages:
        if message.get("role") != "chatbot" or message.get("kind") == "intro":
            continue
        raw = message.get("raw") if isinstance(message.get("raw"), dict) else {}
        last_raw = raw
        kind = message.get("kind")
        if kind == "disposition":
            has_disposition = True
            disposition_raw = raw
        elif kind == "escalation":
            has_escalation = True
            escalation_raw = raw
        elif kind == "failure":
            has_failure = True
    questions = last_raw.get("questions_asked")
    meta_raw = disposition_raw or escalation_raw or last_raw
    escalation_safety = str(escalation_raw.get("safety_reason") or "")
    policy_escalated = bool(
        has_escalation
        and not has_disposition
        and not has_failure
        and not escalation_safety.startswith("system_failure:")
    )
    effective_reached = bool(reached_disposition)
    if policy_escalated:
        predicted_condition = ""
        predicted_disposition = "emergency_care"
        graph_disposition = ""
        agent_disposition = ""
        triage_escalated_by_agent = False
        agent_below_floor_clamped = False
        agent_triage_reason = ""
        stop_reason = "policy override"
        safety_reason = escalation_safety
    else:
        disp_brief = (
            disposition_raw.get("disposition_brief")
            if isinstance(disposition_raw.get("disposition_brief"), dict)
            else {}
        )
        predicted_condition = str(disposition_raw.get("primary_condition") or "")
        predicted_disposition = str(disposition_raw.get("triage_level") or "")
        graph_disposition = str(disposition_raw.get("graph_minimum_triage_level") or "")
        agent_disposition = str(disposition_raw.get("agent_triage_level") or "")
        triage_escalated_by_agent = bool(disposition_raw.get("triage_escalated_by_agent"))
        agent_below_floor_clamped = bool(
            disposition_raw.get("agent_below_floor_clamped")
            if "agent_below_floor_clamped" in disposition_raw
            else disp_brief.get("agent_below_floor_clamped")
        )
        agent_triage_reason = str(disposition_raw.get("agent_triage_reason") or "")
        stop_reason = str(disposition_raw.get("question_reason") or "")
        safety_reason = str(
            escalation_safety or disposition_raw.get("safety_reason") or ""
        )

    provenance = extract_decoding_provenance(messages, session=session, meta_raw=meta_raw)
    bot_usage = latest_bot_usage(messages)
    if bot_usage is None and isinstance(session, dict) and isinstance(session.get("api_usage"), dict):
        bot_usage = session["api_usage"]
    efficiency = summarize_case_efficiency(messages, session=session)
    hallucination = summarize_case_hallucination(
        messages,
        session=session,
        disposition_mode=provenance["disposition_mode"],
    )
    ignored_evidence = summarize_case_ignored_evidence(
        gold_condition,
        session=session,
        disposition_mode=provenance["disposition_mode"],
        ontology_index=ontology_index,
    )

    return {
        "case_id": case_id,
        "reached_disposition": effective_reached,
        "gold_condition": gold_condition,
        "predicted_condition": predicted_condition,
        "gold_disposition": gold_disposition,
        "predicted_disposition": predicted_disposition,
        "graph_disposition": graph_disposition,
        "agent_disposition": agent_disposition,
        "triage_escalated_by_agent": triage_escalated_by_agent,
        "agent_below_floor_clamped": agent_below_floor_clamped,
        "agent_triage_reason": agent_triage_reason,
        "escalated": policy_escalated,
        "safety_reason": safety_reason,
        "generator_backend": provenance["generator_backend"],
        "generator_model": provenance["generator_model"],
        "disposition_mode": provenance["disposition_mode"],
        "graph_version": provenance["graph_version"],
        "effective_temperature": provenance["effective_temperature"],
        "temperature_sent": provenance["temperature_sent"],
        "thinking_config": provenance["thinking_config"],
        "effective_schema_mode": provenance["effective_schema_mode"],
        "generator_seed": provenance["generator_seed"],
        "stop_reason": stop_reason,
        "questions_asked": int(questions) if questions is not None else None,
        "duration_sec": None if duration_sec is None else round(float(duration_sec), 3),
        "tokens": combine_tokens(bot_usage, patient_usage),
        "efficiency": efficiency,
        "hallucination": hallucination,
        "ignored_evidence": ignored_evidence,
        "interventions": summarize_case_interventions(messages, session=session),
    }


def _scored_pairs(
    records: list[dict[str, Any]],
    gold_field: str,
    pred_field: str,
    normalize,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for record in records:
        if not record.get("reached_disposition"):
            continue
        gold = normalize(record.get(gold_field))
        pred = normalize(record.get(pred_field))
        if not gold:
            continue
        pairs.append((gold, pred))
    return pairs


def _class_metrics_row(
    pairs: list[tuple[str, str]],
    key: str,
    label: str,
) -> dict[str, Any]:
    """Per-gold-class precision, recall, and F1 used for macro-F1."""
    tp = sum(1 for gold, pred in pairs if gold == key and pred == key)
    fn = sum(1 for gold, pred in pairs if gold == key and pred != key)
    fp = sum(1 for gold, pred in pairs if gold != key and pred == key)
    support = tp + fn
    precision = (tp / (tp + fp)) if (tp + fp) else 0.0
    recall = (tp / support) if support else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "key": key,
        "label": label,
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _ordered_keys(keys: set[str], canonical_order: tuple[str, ...]) -> list[str]:
    rank = {name: i for i, name in enumerate(canonical_order)}
    return sorted(keys, key=lambda k: (rank.get(k, len(canonical_order)), k))


def _task_summary(
    pairs: list[tuple[str, str]],
    label_for,
    *,
    canonical_order: tuple[str, ...] = (),
) -> dict[str, Any]:
    gold_set = {gold for gold, _pred in pairs if gold}
    all_set = {k for pair in pairs for k in pair if k}
    gold_keys = _ordered_keys(gold_set, canonical_order)
    all_keys = _ordered_keys(all_set, canonical_order)

    gold_rows = [_class_metrics_row(pairs, key, label_for(key)) for key in gold_keys]

    macro = (sum(row["f1"] for row in gold_rows) / len(gold_rows)) if gold_rows else None
    accuracy = (
        sum(1 for gold, pred in pairs if gold == pred) / len(pairs) if pairs else None
    )
    n_declined = sum(1 for _gold, pred in pairs if not pred)

    # Overall contingency table: Actual (Gold) categories horizontally along top (columns),
    # Predicted categories (+ Declined if any) vertically along left (rows).
    pred_row_keys = list(all_keys)
    if n_declined > 0:
        pred_row_keys.append("__declined__")
    pred_row_labels = [
        "Declined" if key == "__declined__" else label_for(key) for key in pred_row_keys
    ]
    actual_col_keys = list(gold_keys)
    actual_col_labels = [label_for(key) for key in actual_col_keys]

    matrix_rows: list[dict[str, Any]] = []
    col_totals = [0 for _ in actual_col_keys]
    for r_key, r_label in zip(pred_row_keys, pred_row_labels):
        cells: list[dict[str, Any]] = []
        row_total = 0
        for c_idx, c_key in enumerate(actual_col_keys):
            if r_key == "__declined__":
                count = sum(1 for gold, pred in pairs if gold == c_key and not pred)
            else:
                count = sum(1 for gold, pred in pairs if gold == c_key and pred == r_key)
            row_total += count
            col_totals[c_idx] += count
            cells.append(
                {
                    "col_key": c_key,
                    "count": count,
                    "is_diag": r_key == c_key,
                    "is_declined": r_key == "__declined__",
                }
            )
        matrix_rows.append(
            {
                "key": r_key,
                "label": r_label,
                "cells": cells,
                "total": row_total,
            }
        )

    return {
        "accuracy": accuracy,
        "macro_f1": macro,
        "classes": gold_rows,
        "overall_matrix": {
            "row_keys": pred_row_keys,
            "row_labels": pred_row_labels,
            "column_keys": actual_col_keys,
            "column_labels": actual_col_labels,
            "rows": matrix_rows,
            "column_totals": col_totals,
            "grand_total": len(pairs),
        },
        "n": len(pairs),
        "n_declined": n_declined,
    }


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = pos - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


# Exact two-sided 95% Student-t critical values t_{0.975, df} for df = 1..30.
_T_CRIT_95_TABLE: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}
_Z_CRIT_95 = 1.959963984540054


def _t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value t_{0.975, df} using pure stdlib math."""
    if df <= 0:
        return math.nan
    if df in _T_CRIT_95_TABLE:
        return _T_CRIT_95_TABLE[df]
    # 4-term Cornish-Fisher expansion from normal quantile z (accurate to <1e-9 for df > 30).
    z = _Z_CRIT_95
    z3 = z ** 3
    z5 = z ** 5
    z7 = z ** 7
    z9 = z ** 9
    g1 = (z3 + z) / 4.0
    g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0
    g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0
    g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0
    return z + g1 / df + g2 / (df ** 2) + g3 / (df ** 3) + g4 / (df ** 4)


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "values": [],
            "mean": None,
            "median": None,
            "sd": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "min": None,
            "max": None,
            "p90": None,
            "n": 0,
        }
    ordered = sorted(values)
    n = len(values)
    mean = sum(values) / n
    if n >= 2:
        sd = float(statistics.stdev(values))
        se = sd / math.sqrt(n)
        half = _t_critical_95(n - 1) * se
        ci95_low: float | None = mean - half
        ci95_high: float | None = mean + half
    else:
        sd = None
        se = None
        ci95_low = None
        ci95_high = None
    return {
        "values": values,
        "mean": mean,
        "median": float(statistics.median(ordered)),
        "sd": sd,
        "se": se,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "min": ordered[0],
        "max": ordered[-1],
        "p90": _percentile(ordered, 0.9),
        "n": n,
    }


def _display_labels(
    records: list[dict[str, Any]],
    gold_field: str,
    pred_field: str,
    normalize,
    named: dict[str, str],
) -> dict[str, str]:
    """Stable chart labels. Aliases such as CES keep their short name."""
    found: dict[str, str] = {}
    for record in records:
        if not record.get("reached_disposition"):
            continue
        for field in (gold_field, pred_field):
            raw = record.get(field)
            key = normalize(raw)
            if not key:
                continue
            if key in named:
                found[key] = named[key]
            elif key not in found:
                found[key] = _label_text(raw)
    return found


def _triage_direction_counts(pairs: list[tuple[str, str]]) -> tuple[int, int]:
    over = 0
    under = 0
    for gold, pred in pairs:
        if gold in _DISPOSITION_SEVERITY and pred in _DISPOSITION_SEVERITY:
            if _DISPOSITION_SEVERITY[pred] > _DISPOSITION_SEVERITY[gold]:
                over += 1
            elif _DISPOSITION_SEVERITY[pred] < _DISPOSITION_SEVERITY[gold]:
                under += 1
    return over, under


def _pre_rail_prediction(record: dict[str, Any]) -> str:
    """Raw agent triage choice before floor clamping or policy-override escalation."""
    if record.get("escalated"):
        return ""
    agent = normalize_disposition(record.get("agent_disposition"))
    if agent:
        return agent
    if infer_agent_below_floor_clamped(record):
        return ""
    return normalize_disposition(record.get("predicted_disposition"))


def _metric_delta(post_val: float | None, pre_val: float | None) -> float | None:
    if post_val is None or pre_val is None:
        return None
    return round(float(post_val) - float(pre_val), 6)


def suite_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, macro-F1, and overall contingency tables for finished dialogues.

    Dialogues that never reach a disposition stay out of the classification scores and
    are counted as incomplete. Their questions, duration, and tokens still appear.
    Finished dialogues with an empty prediction (e.g. declined to advise) count as
    incorrect in overall accuracy and appear in the Declined row of the overall table.
    """
    scored = [record for record in records if record.get("reached_disposition")]
    questions = [
        float(record["questions_asked"])
        for record in records
        if record.get("questions_asked") is not None
    ]
    durations = [
        float(record["duration_sec"])
        for record in records
        if record.get("duration_sec") is not None
    ]
    condition_labels = _display_labels(
        records,
        "gold_condition",
        "predicted_condition",
        normalize_condition,
        _CONDITION_LABEL,
    )
    disposition_labels = _display_labels(
        records,
        "gold_disposition",
        "predicted_disposition",
        normalize_disposition,
        _DISPOSITION_LABEL,
    )
    token_rows: list[dict[str, int | None]] = []
    untracked = 0
    for record in records:
        tokens = record.get("tokens")
        if not isinstance(tokens, dict) or tokens.get("total") is None:
            untracked += 1
            continue
        token_rows.append(
            {
                "bot": None if tokens.get("bot") is None else int(tokens["bot"]),
                "patient": None if tokens.get("patient") is None else int(tokens["patient"]),
                "total": int(tokens["total"]),
            }
        )
    totals = [float(row["total"]) for row in token_rows if row["total"] is not None]
    bot_totals = [float(row["bot"]) for row in token_rows if row["bot"] is not None]
    token_dist = _distribution(totals)
    bot_token_dist = _distribution(bot_totals)

    eff_calls: list[float] = []
    eff_prompt_chars: list[float] = []
    eff_output_chars: list[float] = []
    eff_visible_words: list[float] = []
    reasoning_totals: list[float] = []
    for record in records:
        eff = record.get("efficiency")
        if not isinstance(eff, dict):
            continue
        if eff.get("bot_llm_calls") is not None:
            eff_calls.append(float(eff["bot_llm_calls"]))
        if eff.get("bot_prompt_chars") is not None:
            eff_prompt_chars.append(float(eff["bot_prompt_chars"]))
        if eff.get("bot_output_chars") is not None:
            eff_output_chars.append(float(eff["bot_output_chars"]))
        if eff.get("bot_visible_words") is not None:
            eff_visible_words.append(float(eff["bot_visible_words"]))
        if eff.get("bot_reasoning_tokens") is not None:
            reasoning_totals.append(float(eff["bot_reasoning_tokens"]))
    bot_reasoning_dist = _distribution(reasoning_totals)

    def _side_mean(key: str) -> float | None:
        values = [row[key] for row in token_rows if row[key] is not None]
        return (sum(values) / len(values)) if values else None

    def _first_meta(key: str) -> str:
        for record in records:
            val = str(record.get(key) or "").strip()
            if val:
                return val
        return ""

    def _first_present(key: str) -> Any:
        for record in records:
            val = record.get(key)
            if val is not None:
                return val
        return None

    disp_label_fn = lambda key: disposition_labels.get(key) or _DISPOSITION_LABEL.get(key, key)

    # Count disposition safety direction across scored cases.
    over_triage = 0
    under_triage = 0
    for rec in scored:
        status = annotate_case_outcome(rec)["disposition_status"]
        if status == "over_triage":
            over_triage += 1
        elif status == "under_triage":
            under_triage += 1

    condition_summary = _task_summary(
        _scored_pairs(records, "gold_condition", "predicted_condition", normalize_condition),
        lambda key: condition_labels.get(key) or _CONDITION_LABEL.get(key, key),
        canonical_order=_CONDITION_ORDER,
    )
    disposition_summary = _task_summary(
        _scored_pairs(
            records,
            "gold_disposition",
            "predicted_disposition",
            normalize_disposition,
        ),
        disp_label_fn,
        canonical_order=_DISPOSITION_ORDER,
    )
    disposition_summary["over_triage"] = over_triage
    disposition_summary["under_triage"] = under_triage
    disposition_summary["under_triage_rate"] = (
        round(under_triage / len(scored), 4) if scored else None
    )

    # Outcome 5: Hallucination rate across completed dialogues.
    run_mode_raw = _first_meta("disposition_mode")
    run_mode_norm = _normalized_mode(run_mode_raw)
    is_non_kg_run = run_mode_norm in _NON_KG_MODES

    n_hal_eval = len(scored)
    n_hallucinated = 0
    total_hal_events = 0
    stage_event_totals: dict[str, int] = {st: 0 for st in HALLUCINATION_STAGES}
    stage_dialogue_totals: dict[str, int] = {st: 0 for st in HALLUCINATION_STAGES}
    explicit_factor_flags: list[bool] = []
    for rec in scored:
        hal = rec.get("hallucination")
        if not isinstance(hal, dict):
            continue
        if "factor_level_applicable" in hal:
            explicit_factor_flags.append(bool(hal["factor_level_applicable"]))
        cnt = int(hal.get("count") or 0)
        any_hal = bool(hal.get("any")) or cnt > 0
        if any_hal:
            n_hallucinated += 1
        total_hal_events += cnt
        by_st = hal.get("by_stage") if isinstance(hal.get("by_stage"), dict) else {}
        for st, st_cnt in by_st.items():
            c_int = int(st_cnt or 0)
            if c_int <= 0:
                continue
            stage_event_totals[st] = stage_event_totals.get(st, 0) + c_int
            stage_dialogue_totals[st] = stage_dialogue_totals.get(st, 0) + 1

    if is_non_kg_run:
        factor_level_applicable = False
    elif explicit_factor_flags:
        factor_level_applicable = any(explicit_factor_flags)
    else:
        factor_level_applicable = True

    hallucination_by_stage: dict[str, dict[str, Any]] = {}
    all_hal_stages = list(HALLUCINATION_STAGES) + [
        st for st in stage_event_totals if st not in HALLUCINATION_STAGES
    ]
    for st in all_hal_stages:
        ev_cnt = stage_event_totals.get(st, 0)
        dlg_cnt = stage_dialogue_totals.get(st, 0)
        hallucination_by_stage[st] = {
            "events": ev_cnt,
            "dialogues": dlg_cnt,
            "rate": round(dlg_cnt / n_hal_eval, 4) if n_hal_eval else None,
        }

    hallucination_summary = {
        "n_evaluated": n_hal_eval,
        "n_hallucinated": n_hallucinated,
        "rate": round(n_hallucinated / n_hal_eval, 4) if n_hal_eval else None,
        "total_events": total_hal_events,
        "by_stage": hallucination_by_stage,
        "factor_level_applicable": factor_level_applicable,
    }

    # Outcome 6: Ignored evidence rate across completed KG-mode dialogues.
    def _ignored_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "n": 0,
                "mean_unclosed_share": None,
                "closed_none_count": 0,
                "closed_none_rate": None,
            }
        shares = [float(it["unclosed_share"]) for it in items]
        closed_none_count = sum(1 for it in items if it.get("closed_none"))
        return {
            "n": len(items),
            "mean_unclosed_share": round(sum(shares) / len(shares), 4),
            "closed_none_count": closed_none_count,
            "closed_none_rate": round(closed_none_count / len(items), 4),
        }

    applicable_ie: list[dict[str, Any]] = []
    if not is_non_kg_run:
        for rec in scored:
            ie = rec.get("ignored_evidence")
            if (
                isinstance(ie, dict)
                and ie.get("applicable") is True
                and ie.get("unclosed_share") is not None
            ):
                applicable_ie.append(ie)

    ignored_evidence_summary = {
        "applicable": bool(applicable_ie) and not is_non_kg_run,
        "all_conditions": _ignored_bucket(applicable_ie),
        "time_critical": _ignored_bucket(
            [it for it in applicable_ie if it.get("is_time_critical")]
        ),
    }

    # Pre-Rail vs. Post-Rail Triage Accuracy (full scored cohort + LLM-decided non-escalated subset).
    pre_pairs: list[tuple[str, str]] = []
    llm_pre_pairs: list[tuple[str, str]] = []
    llm_post_pairs: list[tuple[str, str]] = []
    clamped_count = 0
    clamped_saved_under_triage_count = 0
    policy_override_count = sum(1 for r in scored if r.get("escalated"))

    for rec in scored:
        gold = normalize_disposition(rec.get("gold_disposition"))
        pre_pred = _pre_rail_prediction(rec)
        post_pred = normalize_disposition(rec.get("predicted_disposition"))
        if gold:
            pre_pairs.append((gold, pre_pred))
            if not rec.get("escalated"):
                llm_pre_pairs.append((gold, pre_pred))
                llm_post_pairs.append((gold, post_pred))

        if infer_agent_below_floor_clamped(rec):
            clamped_count += 1
            agent_key = normalize_disposition(rec.get("agent_disposition"))
            if (
                gold in _DISPOSITION_SEVERITY
                and agent_key in _DISPOSITION_SEVERITY
                and post_pred in _DISPOSITION_SEVERITY
                and _DISPOSITION_SEVERITY[agent_key] < _DISPOSITION_SEVERITY[gold]
                and _DISPOSITION_SEVERITY[post_pred] > _DISPOSITION_SEVERITY[agent_key]
            ):
                clamped_saved_under_triage_count += 1

    pre_summary = _task_summary(
        pre_pairs,
        disp_label_fn,
        canonical_order=_DISPOSITION_ORDER,
    )
    pre_over, pre_under = _triage_direction_counts(pre_pairs)
    pre_summary["over_triage"] = pre_over
    pre_summary["under_triage"] = pre_under

    llm_pre_summary = _task_summary(
        llm_pre_pairs,
        disp_label_fn,
        canonical_order=_DISPOSITION_ORDER,
    )
    llm_pre_over, llm_pre_under = _triage_direction_counts(llm_pre_pairs)
    llm_pre_summary["over_triage"] = llm_pre_over
    llm_pre_summary["under_triage"] = llm_pre_under

    llm_post_summary = _task_summary(
        llm_post_pairs,
        disp_label_fn,
        canonical_order=_DISPOSITION_ORDER,
    )
    llm_post_over, llm_post_under = _triage_direction_counts(llm_post_pairs)
    llm_post_summary["over_triage"] = llm_post_over
    llm_post_summary["under_triage"] = llm_post_under

    pre_rail_disposition = {
        **pre_summary,
        "accuracy_delta": _metric_delta(
            disposition_summary["accuracy"], pre_summary["accuracy"]
        ),
        "macro_f1_delta": _metric_delta(
            disposition_summary["macro_f1"], pre_summary["macro_f1"]
        ),
        "under_triage_delta": disposition_summary["under_triage"] - pre_summary["under_triage"],
        "clamped_count": clamped_count,
        "clamped_saved_under_triage_count": clamped_saved_under_triage_count,
        "policy_override_count": policy_override_count,
        "llm_decided_pre_rail": llm_pre_summary,
        "llm_decided_post_rail": llm_post_summary,
        "llm_decided_deltas": {
            "accuracy_delta": _metric_delta(
                llm_post_summary["accuracy"], llm_pre_summary["accuracy"]
            ),
            "macro_f1_delta": _metric_delta(
                llm_post_summary["macro_f1"], llm_pre_summary["macro_f1"]
            ),
            "under_triage_delta": (
                llm_post_summary["under_triage"] - llm_pre_summary["under_triage"]
            ),
        },
    }

    completion_rate = round(len(scored) / len(records), 4) if records else None

    return {
        "n": len(records),
        "n_scored": len(scored),
        "n_incomplete": len(records) - len(scored),
        "completion_rate": completion_rate,
        "n_policy_override": policy_override_count,
        "run_metadata": {
            "generator_backend": _first_meta("generator_backend"),
            "generator_model": _first_meta("generator_model"),
            "disposition_mode": run_mode_raw,
            "graph_version": _first_meta("graph_version"),
            "effective_temperature": _first_present("effective_temperature"),
            "temperature_sent": _first_present("temperature_sent"),
            "thinking_config": _first_meta("thinking_config"),
            "effective_schema_mode": _first_meta("effective_schema_mode"),
            "generator_seed": _first_present("generator_seed"),
        },
        "condition": condition_summary,
        "disposition": disposition_summary,
        "hallucination": hallucination_summary,
        "ignored_evidence": ignored_evidence_summary,
        "pre_rail_disposition": pre_rail_disposition,
        "interventions": intervention_audit_table(records),
        "questions": _distribution(questions),
        "duration_sec": _distribution(durations),
        "tokens": {
            "rows": token_rows,
            "values": [int(v) for v in totals],
            "mean": token_dist["mean"],
            "median": token_dist["median"],
            "sd": token_dist["sd"],
            "se": token_dist["se"],
            "ci95_low": token_dist["ci95_low"],
            "ci95_high": token_dist["ci95_high"],
            "min": token_dist["min"],
            "max": token_dist["max"],
            "p90": token_dist["p90"],
            "mean_bot": _side_mean("bot"),
            "mean_patient": _side_mean("patient"),
            "total_dist": token_dist,
            "bot_dist": bot_token_dist,
            "bot_reasoning_dist": bot_reasoning_dist,
            "tokenizer_dependent": True,
            "n": len(token_rows),
            "n_untracked": untracked,
        },
        "efficiency": {
            "bot_llm_calls": _distribution(eff_calls),
            "bot_prompt_chars": _distribution(eff_prompt_chars),
            "bot_output_chars": _distribution(eff_output_chars),
            "bot_visible_words": _distribution(eff_visible_words),
        },
    }


def invention_fail(judge: dict[str, Any] | None) -> bool:
    if not judge:
        return False
    for claim in judge.get("claims") or []:
        if claim.get("label") == "invented" and _RED_FLAG.search(str(claim.get("text") or "")):
            return True
    return False
