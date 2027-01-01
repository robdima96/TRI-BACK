"""Assistant-bubble rephrasing helper for intake questions."""

from __future__ import annotations

import json
import logging

from app.services.amie_kg.json_utils import _first_json_object
from app.services.generator import generate_from_messages, generator_model_configured

_log = logging.getLogger(__name__)

REPHRASE_MAX_CHARS = 1200
REPHRASE_MAX_NEW_TOKENS = 1024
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
    domain_label: str | None = None,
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
    label = (domain_label or "").strip() or "clinical"
    prompt = (
        f"Rewrite the following {label} screening message as one "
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
    payload = _first_json_object(raw)
    if isinstance(payload, dict):
        return str(payload.get("text") or "").strip()
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return (raw or "").strip()
    if isinstance(decoded, dict):
        return str(decoded.get("text") or "").strip()
    return ""


def _rephrase_from_model(
    prompt: str,
    *,
    system_instruction: str | None = None,
) -> str:
    raw = generate_from_messages(
        [{"role": "user", "content": prompt}],
        max_new_tokens=REPHRASE_MAX_NEW_TOKENS,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=_REPHRASE_SCHEMA,
        system_instruction=system_instruction,
    )
    return _parse_rephrase_text(raw)


def rephrase_assistant_text(
    text: str,
    *,
    topic: str | None = None,
    domain_label: str | None = None,
    system_instruction: str | None = None,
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
        rewritten = _rephrase_from_model(
            _rephrase_prompt(original, topic=topic, domain_label=domain_label),
            system_instruction=system_instruction,
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("rephrase LLM failed: %s", exc)
        return None
    if rewritten.strip() != original:
        return rewritten
    _log.info("rephrase matched the original; retrying once")
    try:
        retry = _rephrase_from_model(
            _rephrase_prompt(
                original,
                topic=topic,
                previous=rewritten,
                domain_label=domain_label,
            ),
            system_instruction=system_instruction,
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("rephrase retry failed: %s", exc)
        return ""
    if retry.strip() == original:
        _log.info("rephrase retry still matched the original")
    return retry
