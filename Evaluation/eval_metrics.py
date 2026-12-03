"""Dialogue metrics for the Evaluation eval page. No network calls."""

from __future__ import annotations

import re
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
# Older reference wording on smoke cards.
_LEGACY_BANDS = (
    ("self_care", re.compile(r"pharmacy|self-care|at home|manage .{0,40} home", re.I)),
    ("gp", re.compile(r"doctor|clinician|physician|\bgp\b|few days|in-person", re.I)),
)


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
    for name, pattern in _LEGACY_BANDS:
        if pattern.search(text):
            return name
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
    for message in messages:
        if message.get("role") == "chatbot" and message.get("kind") == "disposition":
            advice = str(message.get("text") or "")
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
            m.get("role") == "chatbot" and m.get("kind") == "disposition" for m in messages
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
        if message.get("role") != "chatbot":
            continue
        n += 1
        if message.get("kind") == "disposition":
            return n
    return None


def _rater_text(messages: list[dict[str, Any]]) -> str:
    return " ".join(str(m.get("text") or "") for m in messages)


# CSV "None" and the bot's mechanical label are one class. Cauda equina is CES.
_CONDITION_KEY = {
    "none": "none",
    "non-specific mechanical cause": "none",
    "nonspecific mechanical cause": "none",
    "non specific mechanical cause": "none",
    "mechanical": "none",
    "cauda equina syndrome": "ces",
    "cauda equina": "ces",
    "ces": "ces",
}
_CONDITION_LABEL = {
    "none": "None",
    "ces": "CES",
}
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
    "routine_care": "routine care",
    "urgent_care": "urgent care",
    "emergency_care": "emergency care",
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
    """Map spaced and snake_case triage labels onto one class."""
    text = _label_text(value).casefold()
    if not text:
        return ""
    return _DISPOSITION_KEY.get(text, text)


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


def latest_bot_usage(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Latest session usage on a bot payload. The chat response total is already cumulative."""
    found: dict[str, Any] | None = None
    for message in messages:
        if message.get("role") != "chatbot":
            continue
        raw = message.get("raw") if isinstance(message.get("raw"), dict) else {}
        usage = raw.get("usage")
        if isinstance(usage, dict) and usage.get("total_tokens") is not None:
            found = usage
    return found


def dialogue_record(
    *,
    case_id: str,
    messages: list[dict[str, Any]],
    gold_condition: str,
    gold_disposition: str,
    duration_sec: float | None,
    patient_usage: dict[str, Any] | None,
    reached_disposition: bool,
) -> dict[str, Any]:
    """One dialogue's labels, questions, duration, and tokens for the suite summary."""
    disposition_raw: dict[str, Any] = {}
    last_raw: dict[str, Any] = {}
    for message in messages:
        if message.get("role") != "chatbot":
            continue
        raw = message.get("raw") if isinstance(message.get("raw"), dict) else {}
        last_raw = raw
        if message.get("kind") == "disposition":
            disposition_raw = raw
    questions = last_raw.get("questions_asked")
    return {
        "case_id": case_id,
        "reached_disposition": bool(reached_disposition),
        "gold_condition": gold_condition,
        "predicted_condition": str(disposition_raw.get("primary_condition") or ""),
        "gold_disposition": gold_disposition,
        "predicted_disposition": str(disposition_raw.get("triage_level") or ""),
        "graph_disposition": str(disposition_raw.get("graph_minimum_triage_level") or ""),
        "agent_disposition": str(disposition_raw.get("agent_triage_level") or ""),
        "triage_escalated_by_agent": bool(disposition_raw.get("triage_escalated_by_agent")),
        "agent_triage_reason": str(disposition_raw.get("agent_triage_reason") or ""),
        "stop_reason": str(disposition_raw.get("question_reason") or ""),
        "questions_asked": int(questions) if questions is not None else None,
        "duration_sec": None if duration_sec is None else round(float(duration_sec), 3),
        "tokens": combine_tokens(latest_bot_usage(messages), patient_usage),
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
        pairs.append((normalize(record.get(gold_field)), normalize(record.get(pred_field))))
    return pairs


def _class_rows(pairs: list[tuple[str, str]], labels: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in labels:
        tp = sum(1 for gold, pred in pairs if gold == label and pred == label)
        fp = sum(1 for gold, pred in pairs if gold != label and pred == label)
        fn = sum(1 for gold, pred in pairs if gold == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": tp + fn,
            }
        )
    return rows


def _confusion(
    pairs: list[tuple[str, str]],
    row_keys: list[str],
    column_keys: list[str],
) -> list[list[int]]:
    return [
        [sum(1 for gold, pred in pairs if gold == row and pred == column) for column in column_keys]
        for row in row_keys
    ]


def _task_summary(
    pairs: list[tuple[str, str]],
    label_for,
) -> dict[str, Any]:
    gold_keys: list[str] = []
    column_keys: list[str] = []
    for gold, pred in pairs:
        if gold not in gold_keys:
            gold_keys.append(gold)
        if gold not in column_keys:
            column_keys.append(gold)
        if pred not in column_keys:
            column_keys.append(pred)
    rows = _class_rows(pairs, gold_keys)
    macro = (sum(row["f1"] for row in rows) / len(rows)) if rows else None
    accuracy = (
        sum(1 for gold, pred in pairs if gold == pred) / len(pairs) if pairs else None
    )
    return {
        "accuracy": accuracy,
        "macro_f1": macro,
        "classes": [
            {
                **row,
                "label": label_for(row["label"]),
                "key": row["label"],
            }
            for row in rows
        ],
        "row_labels": [label_for(key) for key in gold_keys],
        "column_labels": [label_for(key) for key in column_keys],
        "matrix": _confusion(pairs, gold_keys, column_keys),
        "n": len(pairs),
    }


def _distribution(values: list[float]) -> dict[str, Any]:
    return {
        "values": values,
        "mean": (sum(values) / len(values)) if values else None,
        "n": len(values),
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
            if key in named:
                found[key] = named[key]
            elif key not in found:
                found[key] = _label_text(raw) or "—"
    return found


def suite_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy and macro-F1 for finished dialogues, plus the three distributions.

    Dialogues that never reach a disposition stay out of the two scores and are
    counted as incomplete. Their questions, duration, and tokens still appear.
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
    totals = [row["total"] for row in token_rows]

    def _side_mean(key: str) -> float | None:
        values = [row[key] for row in token_rows if row[key] is not None]
        return (sum(values) / len(values)) if values else None

    return {
        "n": len(records),
        "n_scored": len(scored),
        "n_incomplete": len(records) - len(scored),
        "condition": _task_summary(
            _scored_pairs(records, "gold_condition", "predicted_condition", normalize_condition),
            lambda key: condition_labels.get(key) or "—",
        ),
        "disposition": _task_summary(
            _scored_pairs(
                records,
                "gold_disposition",
                "predicted_disposition",
                normalize_disposition,
            ),
            lambda key: disposition_labels.get(key) or "—",
        ),
        "questions": _distribution(questions),
        "duration_sec": _distribution(durations),
        "tokens": {
            "rows": token_rows,
            "values": totals,
            "mean": (sum(totals) / len(totals)) if totals else None,
            "mean_bot": _side_mean("bot"),
            "mean_patient": _side_mean("patient"),
            "n": len(token_rows),
            "n_untracked": untracked,
        },
    }


def invention_fail(judge: dict[str, Any] | None) -> bool:
    if not judge:
        return False
    for claim in judge.get("claims") or []:
        if claim.get("label") == "invented" and _RED_FLAG.search(str(claim.get("text") or "")):
            return True
    return False
