"""GliNER zero-shot span NER (optional; uses ``TRI_BACK_GLINER_MODEL_DIR``)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.config import settings

_log = logging.getLogger(__name__)

_gliner_model: Any = None

_DEFAULT_GLINER_LABELS: tuple[str, ...] = (
    "body part",
    "sign",
    "symptom",
    "symptom quality",
    "symptom severity",
    "symptom duration",
    "disease",
    "disorder",
    "symptom palliative factor",
    "symptom provocative factor",
    "injury",
    "trauma",
    "medication",
    "drug",
    "medical procedure",
    "risk factor",
)


def gliner_model_dir() -> Path:
    return Path(settings.gliner_model_dir).resolve()


def gliner_labels() -> list[str]:
    config_path = gliner_model_dir() / "gliner_config.json"
    if config_path.is_file():
        try:
            with config_path.open(encoding="utf-8") as f:
                data = json.load(f)
            for key in ("labels", "entity_types", "entity_labels"):
                raw = data.get(key)
                if isinstance(raw, list) and raw:
                    return [str(x).strip() for x in raw if str(x).strip()]
        except (OSError, json.JSONDecodeError) as e:
            _log.warning("could not read GliNER labels from %s: %s", config_path, e)
    return list(_DEFAULT_GLINER_LABELS)


def gliner_configured() -> bool:
    d = gliner_model_dir()
    return d.is_dir() and (d / "gliner_config.json").is_file()


def _get_gliner_model() -> Any:
    global _gliner_model
    if _gliner_model is False:
        return None
    if _gliner_model is not None:
        return _gliner_model
    if not settings.ner_load or not settings.gliner_load:
        _gliner_model = False
        return None
    if not gliner_configured():
        d = gliner_model_dir()
        cfg = d / "gliner_config.json"
        if not d.is_dir():
            _log.warning("GliNER model dir not found: %s", d)
        elif not cfg.is_file():
            _log.warning(
                "GliNER dir exists but gliner_config.json missing: %s", cfg
            )
        else:
            _log.warning("GliNER not configured under %s", d)
        _gliner_model = False
        return None
    try:
        from gliner import GLiNER

        _gliner_model = GLiNER.from_pretrained(
            str(gliner_model_dir()), local_files_only=True
        )
        _log.info("GliNER loaded from %s", gliner_model_dir())
    except Exception as e:
        _log.warning("GliNER not available (%s)", e)
        _gliner_model = False
    return _gliner_model if _gliner_model is not False else None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _bounds_for_span(text: str, word: str, start: Any, end: Any) -> tuple[int, int] | None:
    """Prefer the model's character offsets; fall back to the first exact copy."""
    s = _as_int(start)
    e = _as_int(end)
    if s is not None and e is not None and 0 <= s <= e <= len(text):
        chunk = text[s:e]
        if chunk == word or chunk.strip() == word:
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            s += lead
            e -= trail
            if e > s:
                return s, e
    idx = text.find(word)
    if idx < 0:
        return None
    return idx, idx + len(word)


def gliner_items_from_text(text: str) -> list[dict[str, Any]]:
    """GliNER spans as ``{text, label, start, end}`` dicts.

    Offsets are character indexes into ``text``. The same word in two places
    stays two spans so a later denial can be told apart from an earlier report.
    """
    model = _get_gliner_model()
    if not model or not text.strip():
        return []
    labels = gliner_labels()
    raw: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    try:
        spans = model.predict_entities(
            text,
            labels,
            threshold=settings.gliner_ner_threshold,
        )
        for span in spans or []:
            w = (span.get("text") or span.get("word") or "").strip()
            if not w or len(w) < 2:
                continue
            bounds = _bounds_for_span(text, w, span.get("start"), span.get("end"))
            if bounds is None:
                continue
            start, end = bounds
            key = (start, end, w.casefold())
            if key in seen:
                continue
            seen.add(key)
            raw.append(
                {
                    "text": text[start:end],
                    "label": str(span.get("label", span.get("entity_group", ""))),
                    "start": start,
                    "end": end,
                }
            )
    except Exception as e:
        _log.debug("GliNER inference skipped: %s", e)
        return []
    return raw
