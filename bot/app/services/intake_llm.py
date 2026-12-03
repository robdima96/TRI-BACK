"""Intake question validation and assistant-bubble rephrasing helpers."""

from __future__ import annotations

import json
import logging
import re

from app.orchestrator.intake_models import SlotName
from app.services.generator import generate_from_messages, generator_model_configured

_log = logging.getLogger(__name__)

INTAKE_MAX_NEW_TOKENS = 4096
_MIN_QUESTION_WORDS = 5

_OFF_TOPIC_RE = re.compile(
    r"\b("
    r"medication|medications|other medical condition|other health condition|"
    r"comorbid|chronic condition|take any pills"
    r")\b",
    re.I,
)

# Small intent sets. A composed live intake bubble must still ask this slot.
# Comorbidities skips the off-topic regex because that pattern is the topic.
_SLOT_INTENT_RE: dict[str, re.Pattern[str]] = {
    "age": re.compile(r"\b(?:age|old|years?|birth|born)\b", re.I),
    "sex": re.compile(r"\b(?:sex|male|female|gender)\b", re.I),
    "comorbidities": re.compile(
        r"\b(?:comorbid(?:ity|ities)?|health|conditions?|diabetes|arthritis|illness(?:es)?|medical\s+history|diagnosed)\b",
        re.I,
    ),
    "symptom_anchor": re.compile(
        r"\b(?:symptom|symptoms|pain|concern|body|area|bother\w*|hurt\w*)\b",
        re.I,
    ),
    "symptom_quality": re.compile(
        r"\b(?:feel|feels|feeling|describe|sharp|dull|aching|ache|burning|throbbing|stabbing|cramping|quality|like|type|kind|sort|character|sensation)\b",
        re.I,
    ),
    "symptom_severity": re.compile(
        r"\b(?:severe|severity|scale|intense|intensity|rating|rate|bad|strong|hurts?|ten|10)\b",
        re.I,
    ),
    "symptom_duration": re.compile(
        r"\b(?:long|duration|since|started|began|begin|weeks?|days?|months?|hours?|years?|going\s+on)\b",
        re.I,
    ),
    "provocative": re.compile(
        r"\b(?:worse|worsen\w*|aggravat\w*|trigger\w*|provok\w*|flare\w*|intensif\w*|increas\w*)\b",
        re.I,
    ),
    "palliative": re.compile(
        r"\b(?:better|help\w*|reliev\w*|ease\w*|improv\w*|sooth\w*|lessen\w*|reduc\w*|calms?|settles?)\b",
        re.I,
    ),
}

REPHRASE_MAX_CHARS = 1200

_THINKING_TAG_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_INCOMPLETE_FRAGMENT_RE = re.compile(
    r"^(?:how would|how could|what is the|could you describe how|can you describe how|"
    r"would you describe how|how would you|could you tell me how)\s*\??$",
    re.I,
)


def _strip_intake_scaffolding(text: str) -> str:
    """Normalize model output for intake (one plain question; no CoT scaffolding)."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = _THINKING_TAG_RE.sub("", cleaned).strip()
    answer_match = _ANSWER_TAG_RE.search(cleaned)
    if answer_match:
        cleaned = answer_match.group(1).strip()
    return cleaned


def _normalize_question_line(line: str) -> str:
    return line.strip().lstrip("-•*0123456789.) ")


def _question_looks_complete(question: str) -> bool:
    """Reject truncated fragments the model emits when output budget is tight."""
    q = question.strip()
    if not q.endswith("?"):
        return False
    if _INCOMPLETE_FRAGMENT_RE.match(q):
        return False
    words = [w for w in re.split(r"\s+", q.rstrip("?")) if w]
    return len(words) >= _MIN_QUESTION_WORDS


def _sanitize_question(text: str) -> str:
    """
    Extract one complete intake question from model text.

    Intake prompts ask for a single question sentence (no CoT). Prefer the longest
    plausible question line so a short preamble line cannot win over the real question.
    """
    cleaned = _strip_intake_scaffolding(text)
    if not cleaned:
        return ""

    lines = [_normalize_question_line(line) for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    candidates = list(lines)
    if len(lines) <= 1:
        collapsed = " ".join(cleaned.split())
        if collapsed and collapsed not in candidates:
            candidates.append(collapsed)

    question_lines = [c for c in candidates if c.endswith("?")]
    if question_lines:
        best = max(question_lines, key=len)
        if _question_looks_complete(best):
            return best

    partial = _normalize_question_line(candidates[0]) if candidates else ""
    if partial and not partial.endswith("?"):
        _log.debug("intake LLM partial output (no trailing ?): %r", partial[:120])
    return ""


def _question_matches_slot(question: str, slot: SlotName) -> bool:
    """True when ``question`` still asks ``slot``.

    Keywords are the topic check. Comorbidity questions may mention health
    conditions, so the off-topic medication/condition regex does not apply
    to that slot. Other slots still fail that regex.
    """
    text = (question or "").strip()
    if not text:
        return False
    if slot != "comorbidities" and _OFF_TOPIC_RE.search(text):
        return False
    pattern = _SLOT_INTENT_RE.get(slot)
    if pattern is None:
        return False
    return pattern.search(text) is not None


REPHRASE_MAX_NEW_TOKENS = 512
_REPHRASE_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {"text": {"type": "STRING"}},
    "required": ["text"],
}


def _rephrase_prompt(
    original: str,
    *,
    topic: str | None = None,
    previous: str | None = None,
) -> str:
    cleaned_topic = (topic or "").strip()
    if cleaned_topic:
        topic_lines = (
            f"Required topic: {cleaned_topic}\n"
            "The rewrite must ask the same clinical thing as the original on that topic.\n"
        )
    else:
        topic_lines = (
            "Keep the same clinical meaning and ask the same thing as the original.\n"
        )
    prompt = (
        "Rewrite the following musculoskeletal screening message as one "
        "concise, plain-English patient-facing message.\n"
        f"{topic_lines}"
        "The rewritten wording must differ from the original. Do not copy it. "
        "Do not copy the original sentences.\n"
        "Do not add a second question, a diagnosis, triage advice, or "
        "medications unless the original already asks about them.\n"
        "If the message has a short preamble then a question, keep that shape.\n"
        "Output only the rewritten message.\n\n"
        f"Original:\n{original}\n"
    )
    if previous is not None:
        prompt += (
            "\nYour previous wording matched the original and must differ, "
            "while keeping the same clinical task.\n"
            f"Previous wording:\n{previous}\n"
        )
    return prompt


def _parse_rephrase_text(raw: str) -> str:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    if isinstance(payload, dict):
        return str(payload.get("text") or "").strip()
    return ""


def _rephrase_from_model(prompt: str) -> str:
    raw = generate_from_messages(
        [{"role": "user", "content": prompt}],
        max_new_tokens=REPHRASE_MAX_NEW_TOKENS,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=_REPHRASE_SCHEMA,
    )
    return _parse_rephrase_text(raw)


def rephrase_assistant_text(
    text: str,
    *,
    topic: str | None = None,
) -> str | None:
    """Rewrite an intake assistant bubble; keep the same clinical ask.

    ``None`` means the model is unavailable. ``""`` means the model returned
    no usable text, including a retry that raised. Callers treat empty text
    as a validation failure.

    When the first wording matches the original, one follow-up call says so
    and asks for different wording. A second match is returned as-is; the
    session caller refuses to save it.
    """
    original = (text or "").strip()
    if not original:
        return None
    if not generator_model_configured():
        return None
    try:
        rewritten = _rephrase_from_model(_rephrase_prompt(original, topic=topic))
    except Exception as exc:  # noqa: BLE001
        _log.warning("rephrase LLM failed: %s", exc)
        return None
    if rewritten.strip() != original:
        return rewritten
    _log.info("rephrase matched the original; retrying once")
    try:
        retry = _rephrase_from_model(
            _rephrase_prompt(original, topic=topic, previous=rewritten)
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("rephrase retry failed: %s", exc)
        return ""
    if retry.strip() == original:
        _log.info("rephrase retry still matched the original")
    return retry
