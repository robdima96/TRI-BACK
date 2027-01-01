"""Saved knobs for a patient-dialogue run. The prompt text is stored beside this."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from eval_env import default_bot_url, env_bot_url

_REPO = Path(__file__).resolve().parents[1]
_STUDY = _REPO / "prototypes" / "tri_back_study_app"

# Fallback copy — must match prototypes/tri_back_study_app/tri_back_study_app/config.py INTRO_MESSAGE
# and bot/app/domains/low_back/pack.py LOW_BACK_INTRO_MESSAGE.
_FALLBACK_INTRO_MESSAGE = (
    "Hi, I'm TRI-BACK. I'm designed to help rule out concerning patterns "
    "with your low back pain. This is not a medical diagnosis. If you "
    "think you have an emergency, seek urgent care right away. Please provide "
    "accurate and specific answers for best results. Let's start with your age "
    "in years and your sex assigned at birth."
)


def default_intro_message() -> str:
    """Current study prototype opening message (single source of truth, with fallback)."""
    if str(_STUDY) not in sys.path:
        sys.path.insert(0, str(_STUDY))
    try:
        from tri_back_study_app.config import INTRO_MESSAGE

        text = str(INTRO_MESSAGE or "").strip()
        if text:
            return text
    except Exception:  # noqa: BLE001 — fallback when study app tree is absent
        pass
    return _FALLBACK_INTRO_MESSAGE


TRI_BACK_INTRO_MESSAGE = default_intro_message()


def _normalize_eval_disposition_mode(raw: Any) -> str:
    """Normalize saved/submitted disposition_mode to 'amie_kg', 'bayesian', 'amie_llm', or 'free_llm'."""
    value = str(raw or "amie_kg").strip().lower()
    if value == "llm":
        return "amie_kg"
    return value if value in {"amie_kg", "bayesian", "amie_llm", "free_llm"} else "amie_kg"


@dataclass
class DialogueConfig:
    backend: str = "echo"
    model: str = ""
    temperature: float = 0.05
    send_temperature: bool = False
    seed: int | None = None
    thinking_level: str = "MINIMAL"
    max_output_tokens: int = 120
    reply_max_sentences: int = 2
    reply_max_words: int = 35
    turn_retries: int = 2
    n_candidates: int = 1
    max_turns: int = 26
    stall_repeat_limit: int = 3
    attempts: int = 3
    selection: str = "first_passing"
    bot_url: str = field(default_factory=default_bot_url)
    disposition_mode: str = "amie_kg"
    triage_profile_id: str = "low_back"
    allow_persona_override: bool = False
    allow_stub: bool = False
    judge: bool = True
    intro_message: str = field(default_factory=default_intro_message)

    def __post_init__(self) -> None:
        self.disposition_mode = _normalize_eval_disposition_mode(self.disposition_mode)
        self.triage_profile_id = str(self.triage_profile_id or "low_back").strip() or "low_back"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def config_from_mapping(
    raw: dict[str, Any] | None,
    base: DialogueConfig | None = None,
) -> DialogueConfig:
    """Overlay ``raw`` on ``base``. Keys missing from ``raw`` keep the base value.

    A ``TRI_BACK_BOT_URL`` in the environment always wins over a saved bot URL.
    """
    base = base or DialogueConfig()
    data = asdict(base)
    raw = raw or {}
    if "seed" in raw and str(raw["seed"] or "").strip() == "":
        data["seed"] = None
    if "intro_message" in raw and str(raw["intro_message"] or "").strip() == "":
        data["intro_message"] = ""
    for key in data:
        if key not in raw or raw[key] in (None, ""):
            continue
        value = raw[key]
        current = data[key]
        if isinstance(current, bool):
            if isinstance(value, str):
                data[key] = value.strip().lower() in {"1", "true", "yes", "on"}
            else:
                data[key] = bool(value)
        elif isinstance(current, int) and not isinstance(current, bool):
            data[key] = int(value)
        elif isinstance(current, float):
            data[key] = float(value)
        elif key == "seed":
            data[key] = int(value) if str(value).strip() else None
        else:
            data[key] = str(value)
    if data["seed"] == "":
        data["seed"] = None
    data["bot_url"] = env_bot_url() or data["bot_url"]
    return DialogueConfig(**data)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
