"""Wording for paths local code has already chosen. Obligations stay fixed."""

from __future__ import annotations

import logging
import re
from typing import Callable

from app.orchestrator.dormant import DORMANT_REPLY
from app.services.disposition_brief import INSUFFICIENT_INFO_TEXT
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    generate_from_messages,
    generator_model_configured,
    is_generator_system_failure,
    looks_like_instruction_echo,
)
from app.services.intake_llm import _strip_intake_scaffolding
from app.services.wording_checks import (
    dormant_obligations_met,
    hard_risk_obligations_met,
    insufficient_info_obligations_met,
)

_log = logging.getLogger(__name__)

_ECHO_RE = re.compile(
    r"output only the message the patient will read|"
    r"musculoskeletal screening assistant|"
    r"do not restate these instructions",
    re.I,
)


def insufficient_info_patient_text() -> str:
    """Canned insufficient-info copy, or a locked rewrite from ``voice_locked`` up.

    Deterministic and Bayesian callers that never import this helper stay on
    the canned sentence. Do not use this for generator-failure copy.
    """
    return _locked_surface(
        "insufficient_info",
        INSUFFICIENT_INFO_TEXT,
        insufficient_info_obligations_met,
        (
            "You do not yet have enough information to advise.\n"
            "Tell the patient to arrange in-person assessment now because "
            "time-critical questions are still unanswered.\n"
            "Do not recommend self-care, managing at home, routine care, "
            "or a mechanical cause."
        ),
    )


def hard_risk_patient_text(canned: str) -> str:
    """Keep ``apply_policy`` escalation. Only the paragraph may be reworded."""
    fallback = (canned or "").strip()
    return _locked_surface(
        "hard_risk",
        fallback,
        hard_risk_obligations_met,
        (
            "This is a medical emergency.\n"
            "Tell the patient to go to the emergency department or call "
            "emergency services now.\n"
            "Do not recommend self-care, managing at home, routine care, or urgent care."
        ),
    )


def dormant_patient_text() -> str:
    """Dormant path wording. ``canned_dormant`` stays a routing flag."""
    return _locked_surface(
        "dormant",
        DORMANT_REPLY,
        dormant_obligations_met,
        (
            "You cannot provide a diagnosis.\n"
            "Say you can continue only if their symptoms have changed.\n"
            "Do not recommend the emergency department, emergency services, "
            "routine care, or self-care."
        ),
    )


def _locked_surface(
    kind: str,
    canned: str,
    obligations_met: Callable[[str], bool],
    obligation: str,
) -> str:
    if not generator_model_configured():
        return canned
    try:
        raw = generate_from_messages(
            [
                {
                    "role": "user",
                    "content": (
                        "Write the message the patient will read.\n"
                        f"{obligation}\n"
                        "Do not diagnose. Do not prescribe.\n"
                        "Output only the message the patient will read.\n"
                    ),
                }
            ],
            max_new_tokens=DISPOSITION_MAX_NEW_TOKENS,
            temperature=0.2,
        )
    except Exception as exc:  # noqa: BLE001
        _log.info("locked voice %s failed: %s", kind, exc)
        return canned
    text = " ".join(_strip_intake_scaffolding(raw or "").split())
    if (
        not text
        or _ECHO_RE.search(text)
        or looks_like_instruction_echo(text)
        or is_generator_system_failure(text)
        or not obligations_met(text)
    ):
        _log.info("locked voice %s dropped an obligation; using canned copy", kind)
        return canned
    return text
