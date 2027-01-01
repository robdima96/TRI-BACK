"""Remote and local text generation backends for ``generator.py``."""

from __future__ import annotations

import contextvars
import copy
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from app.config import DEFAULT_THINKING_LEVEL, settings

_log = logging.getLogger(__name__)

_MISSING_GENAI = "google-genai not installed; pip install -e '.[generator-api]'"

# ``vertexai=True`` is the Vertex AI / Agent Platform client flag. Google's
# current README also lists ``enterprise=True`` after the Agent Platform
# rename; we keep ``vertexai=True`` and pass project+location explicitly so
# ambient GOOGLE_CLOUD_* / GOOGLE_GENAI_USE_ENTERPRISE cannot override
# TRI_BACK_VERTEX_*.
_vertex_client: Any = None

_USAGE_KEYS = (
    "prompt_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "calls",
    "prompt_chars",
    "output_chars",
)


@dataclass
class _TurnUsage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    prompt_chars: int = 0
    output_chars: int = 0
    effective_schema_mode: str = ""


# One chat request can call the generator several times (analyze, decide, draft/repair).
# The request resets this, and each backend response adds its usage metrics.
_turn_usage: contextvars.ContextVar[_TurnUsage | None] = contextvars.ContextVar(
    "tri_back_turn_usage",
    default=None,
)


def begin_turn_usage() -> None:
    """Start a fresh token counter for the current chat request."""
    _turn_usage.set(_TurnUsage())


def end_turn_usage() -> None:
    """Drop the counter so a later call on this thread is not attributed here."""
    _turn_usage.set(None)


def _as_token_count(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _meta_count(meta: Any, name: str) -> int | None:
    if isinstance(meta, dict):
        return _as_token_count(meta.get(name))
    return _as_token_count(getattr(meta, name, None))


def usage_from_metadata(meta: Any) -> dict[str, int] | None:
    """Vertex ``usage_metadata`` as prompt, output (candidates + thoughts), reasoning, and total.

    Missing or non-numeric metadata returns None so a local backend is not given a fake count.
    """
    if meta is None:
        return None
    prompt = _meta_count(meta, "prompt_token_count")
    candidates = _meta_count(meta, "candidates_token_count")
    thoughts = _meta_count(meta, "thoughts_token_count")
    reported = _meta_count(meta, "total_token_count")
    if prompt is None and candidates is None and thoughts is None and reported is None:
        return None
    prompt_n = prompt or 0
    reasoning_n = thoughts or 0
    output_n = (candidates or 0) + reasoning_n
    summed = prompt_n + output_n
    total_n = reported if reported is not None and reported >= summed else summed
    return {
        "prompt_tokens": prompt_n,
        "output_tokens": output_n,
        "total_tokens": total_n,
        "reasoning_tokens": reasoning_n,
    }


def note_response_usage(response: Any, *, count_call: bool = True) -> None:
    """Add one Vertex response onto the current request, when a counter is active."""
    usage = _turn_usage.get()
    if usage is None or response is None:
        return
    meta = getattr(response, "usage_metadata", None)
    if meta is None and isinstance(response, dict):
        meta = response.get("usage_metadata")
    counted = usage_from_metadata(meta)
    if counted is None:
        return
    if count_call:
        usage.calls += 1
    usage.prompt_tokens += counted["prompt_tokens"]
    usage.output_tokens += counted["output_tokens"]
    usage.total_tokens += counted["total_tokens"]
    usage.reasoning_tokens += counted["reasoning_tokens"]


def _messages_char_count(messages: list[dict[str, str]]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def _note_call_metrics(
    *,
    prompt_chars: int,
    output_chars: int,
    schema_mode: str | None = None,
    is_json_call: bool = False,
    count_call: bool = True,
) -> None:
    """Record tokenizer-invariant call/char counts and effective schema mode."""
    usage = _turn_usage.get()
    if usage is None:
        return
    if count_call:
        usage.calls += 1
    usage.prompt_chars += max(0, int(prompt_chars))
    usage.output_chars += max(0, int(output_chars))
    if schema_mode:
        if is_json_call or not usage.effective_schema_mode:
            usage.effective_schema_mode = schema_mode


def current_turn_usage() -> dict[str, int] | None:
    """This request's accumulated usage totals, or None when no counted call happened."""
    usage = _turn_usage.get()
    if usage is None or usage.calls == 0:
        return None
    return {key: getattr(usage, key) for key in _USAGE_KEYS}


def current_turn_schema_mode() -> str:
    """Return the effective schema mode observed on the active turn, or ``""``."""
    usage = _turn_usage.get()
    if usage is None:
        return ""
    return usage.effective_schema_mode


def add_usage(prior: dict[str, Any] | None, turn: dict[str, Any] | None) -> dict[str, int] | None:
    """Session total plus this request. None when neither side has a real count."""
    def _side(value: dict[str, Any] | None) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    base = _side(prior)
    extra = _side(turn)
    if not base and not extra:
        return None
    if turn is None and not base:
        return None
    return {
        key: int(base.get(key) or 0) + int(extra.get(key) or 0)
        for key in _USAGE_KEYS
    }

_ALLOWED_THINKING = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH"})
_RETRY_ATTEMPTS = 2
_RETRY_SLEEP_SEC = 0.5
_MAX_OUTPUT_TOKENS_CEILING = 8192

# Gemini 3.x publisher models are served at Vertex multi-regions (us, eu, global),
# not Cloud Run regions such as us-central1 (admin_16 404).
_VERTEX_MULTIREGION_LOCATIONS = frozenset({"us", "eu", "global", "asia"})


def vertex_location_is_regional(location: str | None) -> bool:
    """True when ``location`` looks like a Cloud Run / compute region."""
    loc = (location or "").strip().lower()
    if not loc:
        return False
    if loc in _VERTEX_MULTIREGION_LOCATIONS:
        return False
    return "-" in loc


def vertex_location_problem(location: str | None) -> str | None:
    """Human-readable location error, or None when the value is usable."""
    loc = (location or "").strip()
    if not loc:
        return "TRI_BACK_VERTEX_LOCATION not set"
    if vertex_location_is_regional(loc):
        return (
            f"TRI_BACK_VERTEX_LOCATION={loc!r} is a Cloud Run regional location; "
            "Gemini 3.5 Flash-Lite requires a Vertex multi-region "
            f"({', '.join(sorted(_VERTEX_MULTIREGION_LOCATIONS))})"
        )
    return None


def _genai_types() -> Any:
    try:
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(_MISSING_GENAI) from exc
    return types


def _split_system_messages(
    messages: list[dict[str, str]],
) -> tuple[str | None, list[dict[str, str]]]:
    """Peel ``role=system`` turns into a Vertex system_instruction string."""
    parts: list[str] = []
    rest: list[dict[str, str]] = []
    for turn in messages:
        if turn.get("role") == "system":
            content = (turn.get("content") or "").strip()
            if content:
                parts.append(content)
        else:
            rest.append(turn)
    instruction = "\n\n".join(parts) if parts else None
    return instruction, rest


def normalize_system_messages(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Merge all ``role=system`` turns into one leading system turn and drop empty turns."""
    system_instruction, chat_messages = _split_system_messages(messages)
    return (
        [{"role": "system", "content": system_instruction}] if system_instruction else []
    ) + [
        {
            "role": str(m.get("role") or "user"),
            "content": str(m.get("content") or ""),
        }
        for m in chat_messages
        if str(m.get("content") or "").strip()
    ]


def bumped_output_tokens(max_new_tokens: int) -> int | None:
    """Return doubled output token budget up to ceiling, or None when already at ceiling."""
    if max_new_tokens < _MAX_OUTPUT_TOKENS_CEILING:
        return min(max_new_tokens * 2, _MAX_OUTPUT_TOKENS_CEILING)
    return None


def _to_contents(chat_messages: list[dict[str, str]], types: Any) -> list[Any]:
    """Map TRI-BACK chat dicts to google-genai Content objects.

    Last turn must be ``user`` — Gemini 3.5 Flash-Lite rejects a trailing
    ``model`` role.
    """
    contents: list[Any] = []
    for turn in chat_messages:
        role = "model" if turn.get("role") == "assistant" else "user"
        text = turn.get("content") or ""
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=text)])
        )
    if contents and getattr(contents[-1], "role", None) == "model":
        raise ValueError(
            "Vertex generate_content requires the last contents turn to be role=user"
        )
    return contents


def _ensure_vertex_client() -> Any:
    global _vertex_client
    if _vertex_client is not None:
        return _vertex_client
    if not settings.vertex_project_id or not settings.vertex_location:
        raise RuntimeError(
            "TRI_BACK_VERTEX_PROJECT_ID and TRI_BACK_VERTEX_LOCATION must be set"
        )
    problem = vertex_location_problem(settings.vertex_location)
    if problem:
        raise RuntimeError(problem)
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(_MISSING_GENAI) from exc
    _log.info(
        "vertex client project=%s location=%s model=%s",
        settings.vertex_project_id,
        settings.vertex_location,
        settings.generator_model,
    )
    _vertex_client = genai.Client(
        vertexai=True,
        project=settings.vertex_project_id,
        location=settings.vertex_location,
    )
    return _vertex_client


def _normalize_thinking_level(thinking_level: str | None) -> str:
    level = (thinking_level or DEFAULT_THINKING_LEVEL).strip().upper()
    if level not in _ALLOWED_THINKING:
        raise ValueError(f"unsupported thinking_level: {thinking_level!r}")
    return level


def _is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    try:
        if int(status) in {429, 500, 502, 503, 504}:
            return True
    except (TypeError, ValueError):
        pass
    name = type(exc).__name__.lower()
    blob = f"{name} {exc}".lower()
    return any(
        token in blob
        for token in (
            "unavailable",
            "timeout",
            "servererror",
            "too many requests",
            "resourceexhausted",
            "503",
            "429",
        )
    )


def _log_near_cap_usage(response: Any, max_new_tokens: int) -> None:
    """Warn when candidates + thoughts consume >= 90% of the output budget."""
    if max_new_tokens <= 0:
        return
    meta = getattr(response, "usage_metadata", None)
    if meta is None and isinstance(response, dict):
        meta = response.get("usage_metadata")
    candidates = _meta_count(meta, "candidates_token_count") or 0
    thoughts = _meta_count(meta, "thoughts_token_count") or 0
    total_out = candidates + thoughts
    if total_out >= int(max_new_tokens * 0.9):
        _log.warning(
            "vertex output near cap: candidates=%s thoughts=%s total_out=%s max_output_tokens=%s",
            candidates,
            thoughts,
            total_out,
            max_new_tokens,
        )


def generate_vertex(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Generate via google-genai on Vertex.

    By default (``settings.vertex_send_temperature=False``), ``temperature`` is
    omitted to respect Gemini 3.x vendor guidance. When
    ``settings.vertex_send_temperature=True``, the uniform
    ``settings.generator_temperature`` override (or call-site ``temperature``) is
    passed explicitly.
    """
    eff_temp = (
        float(settings.generator_temperature)
        if settings.generator_temperature is not None
        else float(temperature)
    )
    types = _genai_types()
    client = _ensure_vertex_client()
    system_instruction, chat_messages = _split_system_messages(messages)
    contents = _to_contents(chat_messages, types)
    if not contents:
        raise GenerationEmptyError("generation_empty: no user contents")

    prompt_chars = (len(system_instruction) if system_instruction else 0) + sum(
        len(str(m.get("content") or "")) for m in chat_messages
    )
    is_json_call = bool(response_schema or response_mime_type == "application/json")
    if response_schema:
        vertex_schema_mode = "vertex_schema"
    elif response_mime_type == "application/json":
        vertex_schema_mode = "vertex_json"
    else:
        vertex_schema_mode = "plain"

    level = _normalize_thinking_level(thinking_level or settings.thinking_level)

    def _supports_thinking(model_name: str) -> bool:
        m = (model_name or "").strip().lower()
        return any(tok in m for tok in ("gemini-2.5", "gemini-3", "thinking"))

    def _call(
        thinking: str,
        *,
        output_tokens: int = max_new_tokens,
        use_thinking: bool = True,
    ) -> str:
        config_kwargs: dict[str, Any] = {
            "max_output_tokens": output_tokens,
        }
        if settings.vertex_send_temperature:
            config_kwargs["temperature"] = float(eff_temp)
        if use_thinking and _supports_thinking(settings.generator_model):
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking,
                include_thoughts=False,
            )
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_schema:
            config_kwargs["response_schema"] = response_schema
        config = types.GenerateContentConfig(**config_kwargs)

        last_exc: BaseException | None = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model=settings.generator_model,
                    contents=contents,
                    config=config,
                )
                note_response_usage(response, count_call=False)
                _log_near_cap_usage(response, output_tokens)
                try:
                    text = _extract_response_text(
                        response,
                        reject_max_tokens=(response_mime_type == "application/json"),
                    )
                except GenerationEmptyError:
                    _note_call_metrics(
                        prompt_chars=prompt_chars,
                        output_chars=0,
                        schema_mode=vertex_schema_mode,
                        is_json_call=is_json_call,
                        count_call=True,
                    )
                    raise
                _note_call_metrics(
                    prompt_chars=prompt_chars,
                    output_chars=len(text),
                    schema_mode=vertex_schema_mode,
                    is_json_call=is_json_call,
                    count_call=True,
                )
                return text
            except GenerationEmptyError:
                raise
            except Exception as exc:
                last_exc = exc
                if use_thinking and "thinking" in str(exc).lower():
                    _log.info("vertex model rejected thinking_config; retrying without it")
                    return _call(
                        thinking,
                        output_tokens=output_tokens,
                        use_thinking=False,
                    )
                if attempt + 1 < _RETRY_ATTEMPTS and _is_retryable(exc):
                    _log.warning(
                        "vertex generate retry after %s: %s",
                        type(exc).__name__,
                        exc,
                    )
                    time.sleep(_RETRY_SLEEP_SEC)
                    continue
                raise
        raise last_exc  # pragma: no cover

    try:
        return _call(level)
    except GenerationEmptyError as exc:
        bumped = bumped_output_tokens(max_new_tokens)
        if _is_max_tokens_finish(exc.finish_reason) and bumped is not None:
            retry_level = (
                DEFAULT_THINKING_LEVEL if level != DEFAULT_THINKING_LEVEL else level
            )
            _log.warning(
                "vertex generate hit MAX_TOKENS at max_output_tokens=%d thinking=%s; "
                "retrying with max_output_tokens=%d thinking=%s",
                max_new_tokens,
                level,
                bumped,
                retry_level,
            )
            time.sleep(_RETRY_SLEEP_SEC)
            return _call(retry_level, output_tokens=bumped)
        if level != DEFAULT_THINKING_LEVEL:
            _log.warning(
                "vertex generate empty at thinking=%s; retrying at %s",
                level,
                DEFAULT_THINKING_LEVEL,
            )
            time.sleep(_RETRY_SLEEP_SEC)
            return _call(DEFAULT_THINKING_LEVEL)
        raise


class GenerationEmptyError(RuntimeError):
    """Vertex (or other) generation returned no usable text."""

    def __init__(self, message: str, *, finish_reason: Any = None) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason


class GenerationTruncatedError(GenerationEmptyError):
    """Vertex hit MAX_TOKENS and the JSON/text candidate was truncated."""


def _finish_reason_name(finish: Any) -> str:
    if finish is None:
        return "unknown"
    name = getattr(finish, "name", None)
    if isinstance(name, str) and name:
        return name
    return str(finish)


def _is_max_tokens_finish(finish: Any) -> bool:
    name = _finish_reason_name(finish).upper()
    if "MAX_TOKEN" in name or name == "LENGTH":
        return True
    # google-genai uses a string enum; older Vertex numeric MAX_TOKENS == 2.
    try:
        return int(finish) == 2
    except (TypeError, ValueError):
        return name in {"2", "FINISHREASON.MAX_TOKENS"}


def _extract_response_text(response: Any, *, reject_max_tokens: bool = False) -> str:
    """Concatenate all text parts of the first candidate.

    Thinking models can return multiple content parts (thought summary plus
    answer). Walk parts and skip those flagged as thoughts so they never leak
    into visible / JSON output.

    Empty candidates log ``finish_reason`` / safety metadata. Empty + MAX_TOKENS
    raises :class:`GenerationEmptyError` so callers treat it as generation failure
    instead of silently parsing ``""``. Non-empty + MAX_TOKENS raises
    :class:`GenerationTruncatedError` when ``reject_max_tokens`` is True
    (JSON callers) and otherwise returns the truncated text.
    """
    candidates = getattr(response, "candidates", None) or []
    last_finish: Any = None
    saw_candidate = False
    for candidate in candidates:
        saw_candidate = True
        finish = getattr(candidate, "finish_reason", None)
        last_finish = finish
        finish_name = _finish_reason_name(finish)
        safety = getattr(candidate, "safety_ratings", None)
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        n_parts, n_thought, n_text = _part_counts(parts)
        texts: list[str] = []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", "") or ""
            if part_text:
                texts.append(part_text)
        if texts:
            joined = "".join(texts).strip()
            if joined:
                if _is_max_tokens_finish(finish):
                    _log.warning(
                        "vertex candidate truncated finish_reason=%s text_len=%d "
                        "n_parts=%s n_thought_parts=%s n_text_parts=%s",
                        finish_name,
                        len(joined),
                        n_parts,
                        n_thought,
                        n_text,
                    )
                    if reject_max_tokens:
                        raise GenerationTruncatedError(
                            f"generation_truncated: finish_reason={finish_name} (MAX_TOKENS)",
                            finish_reason=finish,
                        )
                return joined
        _log.warning(
            "vertex candidate empty text finish_reason=%s safety=%s "
            "n_parts=%s n_thought_parts=%s n_text_parts=%s prompt_feedback=%s",
            finish_name,
            safety,
            n_parts,
            n_thought,
            n_text,
            getattr(response, "prompt_feedback", None),
        )

    # Do not fall back to ``response.text`` after walking candidates: it can
    # include thought parts that we just stripped.
    if not saw_candidate:
        try:
            text = (response.text or "").strip()
        except (ValueError, AttributeError):
            text = ""
        if text:
            return text

    finish_name = _finish_reason_name(last_finish)
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if saw_candidate and _is_max_tokens_finish(last_finish):
        raise GenerationEmptyError(
            f"generation_empty: finish_reason={finish_name} (MAX_TOKENS)",
            finish_reason=last_finish,
        )
    if saw_candidate:
        raise GenerationEmptyError(
            f"generation_empty: finish_reason={finish_name}",
            finish_reason=last_finish,
        )
    _log.warning(
        "vertex response had no candidates and no .text prompt_feedback=%s",
        prompt_feedback,
    )
    raise GenerationEmptyError("generation_empty: no candidates")


def _part_counts(parts: list[Any]) -> tuple[int, int, int]:
    n_parts = len(parts)
    n_thought = 0
    n_text = 0
    for part in parts:
        if getattr(part, "thought", False):
            n_thought += 1
        elif (getattr(part, "text", "") or "").strip():
            n_text += 1
    return n_parts, n_thought, n_text


def _note_openai_usage(usage_obj: Any, *, count_call: bool = True) -> None:
    usage = _turn_usage.get()
    if usage is None or not isinstance(usage_obj, dict):
        return
    prompt_n = _as_token_count(usage_obj.get("prompt_tokens"))
    output_n = _as_token_count(usage_obj.get("completion_tokens"))
    total_n = _as_token_count(usage_obj.get("total_tokens"))
    reasoning_n: int | None = None
    details = usage_obj.get("completion_tokens_details")
    if isinstance(details, dict):
        reasoning_n = _as_token_count(details.get("reasoning_tokens"))
    if reasoning_n is None:
        reasoning_n = _as_token_count(usage_obj.get("reasoning_tokens"))
    if (
        prompt_n is None
        and output_n is None
        and total_n is None
        and reasoning_n is None
    ):
        return
    p = prompt_n or 0
    o = output_n or 0
    r = reasoning_n or 0
    t = total_n if total_n is not None and total_n >= p + o else p + o
    if count_call:
        usage.calls += 1
    usage.prompt_tokens += p
    usage.output_tokens += o
    usage.total_tokens += t
    usage.reasoning_tokens += r


_REASONING_BLOCK_RE = re.compile(
    r"<(thought|think)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)


def _strip_reasoning_blocks(text: str) -> tuple[str, bool]:
    """Defensively strip leaked ``<thought>...</thought>`` or ``<think>...</think>`` blocks."""
    if not text:
        return "", False
    cleaned, count = _REASONING_BLOCK_RE.subn("", text)
    if count > 0:
        return cleaned.strip(), True
    return text, False


_OPENAI_STRICT_SCHEMA_UNSUPPORTED: set[tuple[str, str]] = set()
_OPENAI_MAX_COMPLETION_TOKENS_MODELS: set[tuple[str, str]] = set()

_SCHEMA_REJECTION_TOKENS = (
    "response_format",
    "json_schema",
    "strict",
    "additionalproperties",
    "structured output",
    "not supported",
    "unsupported",
)

_MAX_TOKENS_REJECTION_TOKENS = (
    "max_completion_tokens",
    "unsupported",
    "not supported",
    "unrecognized",
    "unknown",
    "extra_forbidden",
    "deprecated",
    "invalid",
)


def clear_openai_schema_fallback_cache() -> None:
    """Clear cached OpenAI-compatible (url, model) fallback sets (schema & token parameter)."""
    _OPENAI_STRICT_SCHEMA_UNSUPPORTED.clear()
    _OPENAI_MAX_COMPLETION_TOKENS_MODELS.clear()


def _to_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a JSON schema and enforce OpenAI strict-mode requirements recursively."""
    strict_schema = copy.deepcopy(schema)

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        node_type = node.get("type")
        if isinstance(node_type, str):
            node["type"] = node_type.lower()
        elif isinstance(node_type, list):
            node["type"] = [
                t.lower() if isinstance(t, str) else t for t in node_type
            ]
        if node.get("type") == "object":
            node["additionalProperties"] = False
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
        props = node.get("properties")
        if isinstance(props, dict):
            for prop_schema in props.values():
                _walk(prop_schema)
        items = node.get("items")
        if isinstance(items, dict):
            _walk(items)
        elif isinstance(items, list):
            for item_schema in items:
                _walk(item_schema)
        for combiner in ("anyOf", "oneOf", "allOf"):
            branches = node.get(combiner)
            if isinstance(branches, list):
                for branch in branches:
                    _walk(branch)

    _walk(strict_schema)
    return strict_schema


def _is_schema_rejection_error(resp: Any) -> bool:
    """True when an HTTP 400/422 response indicates unsupported response_format/schema."""
    if getattr(resp, "status_code", None) not in (400, 422):
        return False
    raw_text = getattr(resp, "text", "") or ""
    body = raw_text.lower() if isinstance(raw_text, str) else str(raw_text).lower()
    return any(token in body for token in _SCHEMA_REJECTION_TOKENS)


def _is_max_tokens_rejection_error(resp: Any) -> bool:
    """True when an HTTP 400/422 response indicates ``max_tokens`` should be ``max_completion_tokens``."""
    if getattr(resp, "status_code", None) not in (400, 422):
        return False
    raw_text = getattr(resp, "text", "") or ""
    body = raw_text.lower() if isinstance(raw_text, str) else str(raw_text).lower()
    if "max_tokens" not in body:
        return False
    return any(token in body for token in _MAX_TOKENS_REJECTION_TOKENS)


def generate_openai_compat(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float = 0.2,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
    schema_name: str = "tri_back_response",
) -> str:
    """Generate via any OpenAI-compatible ``/chat/completions`` HTTP endpoint."""
    import httpx

    base = (settings.openai_base_url or "").strip().rstrip("/")
    if not base:
        raise RuntimeError("TRI_BACK_OPENAI_BASE_URL is required for openai_compat backend")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    auth_mode = (settings.openai_auth or "api_key").strip().lower()
    headers = {"Content-Type": "application/json"}
    if auth_mode == "adc":
        from app.services.vertex_auth import mint_adc_bearer_token

        headers["Authorization"] = f"Bearer {mint_adc_bearer_token()}"
    elif settings.openai_api_key:
        headers["Authorization"] = f"Bearer {settings.openai_api_key}"

    timeout_sec = float(settings.openai_timeout_sec)
    eff_temp = (
        float(settings.generator_temperature)
        if settings.generator_temperature is not None
        else float(temperature)
    )

    normalized_messages = normalize_system_messages(messages)
    prompt_chars = _messages_char_count(normalized_messages)
    model_key = (url, settings.generator_model)
    use_max_completion_tokens = model_key in _OPENAI_MAX_COMPLETION_TOKENS_MODELS
    is_json_call = response_mime_type == "application/json"
    active_response_format: dict[str, Any] | None = None
    if is_json_call:
        if (
            response_schema
            and settings.openai_strict_schema
            and model_key not in _OPENAI_STRICT_SCHEMA_UNSUPPORTED
        ):
            active_response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": _to_openai_strict_schema(response_schema),
                },
            }
        else:
            active_response_format = {"type": "json_object"}

    def _active_schema_mode() -> str:
        if isinstance(active_response_format, dict):
            rf_t = str(active_response_format.get("type") or "").strip()
            if rf_t:
                return rf_t
        return "plain"

    def _call_once(output_tokens: int) -> str:
        nonlocal active_response_format, use_max_completion_tokens
        last_exc: BaseException | None = None
        refreshed_adc = False
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                while True:
                    token_param = (
                        "max_completion_tokens"
                        if use_max_completion_tokens
                        else "max_tokens"
                    )
                    payload: dict[str, Any] = {
                        "model": settings.generator_model,
                        "messages": normalized_messages,
                        token_param: int(output_tokens),
                        "temperature": float(eff_temp),
                    }
                    if settings.openai_enable_thinking is not None:
                        payload["chat_template_kwargs"] = {
                            "enable_thinking": bool(settings.openai_enable_thinking)
                        }
                    if settings.generator_seed is not None:
                        payload["seed"] = int(settings.generator_seed)
                    if active_response_format is not None:
                        payload["response_format"] = active_response_format
                    resp = httpx.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=timeout_sec,
                    )
                    if (
                        auth_mode == "adc"
                        and not refreshed_adc
                        and getattr(resp, "status_code", None) == 401
                    ):
                        from app.services.vertex_auth import mint_adc_bearer_token

                        refreshed_adc = True
                        headers["Authorization"] = (
                            f"Bearer {mint_adc_bearer_token(force_refresh=True)}"
                        )
                        _log.warning(
                            "openai_compat received 401 with ADC bearer; refreshed token and retrying once"
                        )
                        continue
                    if not use_max_completion_tokens and _is_max_tokens_rejection_error(resp):
                        _OPENAI_MAX_COMPLETION_TOKENS_MODELS.add(model_key)
                        use_max_completion_tokens = True
                        _log.warning(
                            "openai_compat max_tokens rejected "
                            "(status=%s model=%s); falling back to max_completion_tokens",
                            getattr(resp, "status_code", None),
                            settings.generator_model,
                        )
                        continue
                    rf_type = (
                        active_response_format.get("type")
                        if isinstance(active_response_format, dict)
                        else None
                    )
                    if rf_type == "json_schema" and _is_schema_rejection_error(resp):
                        _OPENAI_STRICT_SCHEMA_UNSUPPORTED.add(model_key)
                        _log.warning(
                            "openai_compat strict json_schema rejected "
                            "(status=%s model=%s); falling back to json_object",
                            getattr(resp, "status_code", None),
                            settings.generator_model,
                        )
                        active_response_format = {"type": "json_object"}
                        continue
                    if rf_type == "json_object" and _is_schema_rejection_error(resp):
                        _log.warning(
                            "openai_compat json_object rejected "
                            "(status=%s model=%s); retrying without response_format",
                            getattr(resp, "status_code", None),
                            settings.generator_model,
                        )
                        active_response_format = None
                        continue
                    break

                resp.raise_for_status()
                data = resp.json()
                _note_openai_usage(data.get("usage"), count_call=False)
                schema_mode = _active_schema_mode()
                choices = data.get("choices") or []
                if not choices or not isinstance(choices[0], dict):
                    _note_call_metrics(
                        prompt_chars=prompt_chars,
                        output_chars=0,
                        schema_mode=schema_mode,
                        is_json_call=is_json_call,
                        count_call=True,
                    )
                    raise GenerationEmptyError("generation_empty: no choices")
                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") or {}
                raw_text = str(msg.get("content") or "").strip()
                text, stripped_reasoning = _strip_reasoning_blocks(raw_text)
                if stripped_reasoning:
                    _log.warning(
                        "openai_compat stripped leaked reasoning block "
                        "(model=%s raw_len=%d clean_len=%d)",
                        settings.generator_model,
                        len(raw_text),
                        len(text),
                    )
                _note_call_metrics(
                    prompt_chars=prompt_chars,
                    output_chars=len(text),
                    schema_mode=schema_mode,
                    is_json_call=is_json_call,
                    count_call=True,
                )
                if not text:
                    if _is_max_tokens_finish(finish_reason):
                        raise GenerationEmptyError(
                            f"generation_empty: finish_reason={finish_reason} (MAX_TOKENS)",
                            finish_reason=finish_reason,
                        )
                    raise GenerationEmptyError(
                        "generation_empty: empty content",
                        finish_reason=finish_reason,
                    )
                if _is_max_tokens_finish(finish_reason):
                    _log.warning(
                        "openai_compat candidate truncated finish_reason=%s "
                        "text_len=%d max_tokens=%d",
                        finish_reason,
                        len(text),
                        output_tokens,
                    )
                    if response_mime_type == "application/json":
                        raise GenerationTruncatedError(
                            f"generation_truncated: finish_reason={finish_reason} (MAX_TOKENS)",
                            finish_reason=finish_reason,
                        )
                return text
            except GenerationEmptyError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < _RETRY_ATTEMPTS and _is_retryable(exc):
                    time.sleep(_RETRY_SLEEP_SEC)
                    continue
                raise
        raise last_exc  # pragma: no cover

    requested_tokens = int(max_new_tokens)
    try:
        return _call_once(requested_tokens)
    except (GenerationEmptyError, GenerationTruncatedError) as exc:
        bumped = bumped_output_tokens(requested_tokens)
        if _is_max_tokens_finish(exc.finish_reason) and bumped is not None:
            _log.warning(
                "openai_compat generate hit MAX_TOKENS at max_tokens=%d "
                "(finish_reason=%s); retrying with max_tokens=%d",
                requested_tokens,
                exc.finish_reason,
                bumped,
            )
            time.sleep(_RETRY_SLEEP_SEC)
            return _call_once(bumped)
        raise
