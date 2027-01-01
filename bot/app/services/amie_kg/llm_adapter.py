"""Shared structured-JSON LLM adapter for AMIE Steps 1, 2, and 3."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from app.config import settings
from app.services.amie_kg.json_utils import _first_json_object
from app.services.amie_kg.trace_schemas import AgentStep
from app.services.generator import generate_from_messages, generator_model_configured
from app.services.generator_backends import GenerationEmptyError

_log = logging.getLogger(__name__)
_REAL_GENERATE_FROM_MESSAGES = generate_from_messages

T = TypeVar("T")


@dataclass
class StructuredJsonResult(Generic[T]):
    """Outcome of a bounded structured-JSON LLM invocation with retry."""

    ok: bool
    value: T | None = None
    raw: str = ""
    attempts: int = 0
    error: str = ""
    error_kind: str = ""  # "", "empty", "invalid", "exception"
    exception: Exception | None = None
    messages: list[dict[str, str]] = field(default_factory=list)
    retry_reasons: list[str] = field(default_factory=list)


def call_llm_model(
    messages: list[dict[str, str]],
    *,
    schema: dict[str, Any],
    model: Any = None,
    generate_fn: Callable[..., str] | None = None,
    unconfigured_error: Callable[[], Exception],
    max_new_tokens: int = 4096,
    temperature: float = 0.1,
    thinking_level: str | None = None,
    system_instruction: str | None = None,
) -> str:
    """Invoke an injected ``model`` callable/object or ``generate_from_messages``.

    ``generate_fn`` allows callers (``analyzer.py`` / ``reasoner.py``) to pass
    their module-level ``generate_from_messages`` symbol so test monkeypatches
    on either module continue to work without requiring live credentials.
    """
    if model is not None:
        fn: Callable[..., Any] | None = None
        if callable(model):
            fn = model
        elif hasattr(model, "generate") and callable(model.generate):
            fn = model.generate
        elif hasattr(model, "invoke") and callable(model.invoke):
            fn = model.invoke
        if fn is None:
            raise TypeError(f"unsupported model object: {type(model).__name__}")

        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            if has_var_kw or "response_schema" in sig.parameters:
                kwargs["response_schema"] = schema
            if has_var_kw or "response_mime_type" in sig.parameters:
                kwargs["response_mime_type"] = "application/json"
        except (TypeError, ValueError):
            pass

        raw = fn(messages, **kwargs)
        return raw if isinstance(raw, str) else str(raw or "")

    active_generate = generate_fn if generate_fn is not None else generate_from_messages
    if (
        active_generate is _REAL_GENERATE_FROM_MESSAGES
        and not generator_model_configured()
    ):
        raise unconfigured_error()

    return (
        active_generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            thinking_level=thinking_level or settings.thinking_level,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system_instruction,
        )
        or ""
    )


def invoke_structured_json(
    messages: Sequence[Mapping[str, str]],
    *,
    schema: dict[str, Any],
    validator: Callable[[dict[str, Any] | None], tuple[bool, Any]],
    model: Any = None,
    generate_fn: Callable[..., str] | None = None,
    unconfigured_error: Callable[[], Exception] | None = None,
    max_new_tokens: int = 4096,
    temperature: float = 0.1,
    thinking_level: str | None = None,
    system_instruction: str | None = None,
    max_attempts: int = 2,
    empty_retry_prompt: str = "",
    invalid_retry_prompt: Callable[[str, dict[str, Any] | None], str] | str | None = None,
    on_invalid: Callable[[int, str, dict[str, Any] | None], None] | None = None,
    steps: list[AgentStep] | None = None,
    notes: list[str] | None = None,
    retry_note: str = "",
    step_label: str = "",
    passthrough_exceptions: tuple[type[BaseException], ...] = (),
) -> StructuredJsonResult[Any]:
    """Run a bounded (default 2-attempt) structured-JSON LLM call with validation retry.

    Calls :func:`call_llm_model`, catches :class:`GenerationEmptyError` to retry
    once, parses the first JSON object via :func:`_first_json_object`, and runs
    ``validator(parsed) -> (is_valid, parsed_value_or_error_tag)``.

    When ``steps`` is provided, appends ``AgentStep(status="error" | "invalid")``
    on failed attempts. When ``notes`` and ``retry_note`` are provided, appends
    ``retry_note`` on retry attempts (attempt > 1).
    """
    current_messages: list[dict[str, str]] = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in messages
    ]
    effective_max_attempts = max(1, int(max_attempts))
    err_factory = (
        unconfigured_error
        if unconfigured_error is not None
        else (lambda: RuntimeError("generator_not_configured"))
    )
    label = (step_label or "").strip()
    retry_reasons: list[str] = []
    last_error = ""
    last_raw = ""

    for attempt in range(1, effective_max_attempts + 1):
        if attempt > 1 and notes is not None and retry_note:
            notes.append(retry_note)

        last_raw = ""
        try:
            last_raw = call_llm_model(
                current_messages,
                schema=schema,
                model=model,
                generate_fn=generate_fn,
                unconfigured_error=err_factory,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                thinking_level=thinking_level,
                system_instruction=system_instruction,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed or retry GenerationEmptyError
            if passthrough_exceptions and isinstance(exc, passthrough_exceptions):
                raise
            if isinstance(exc, GenerationEmptyError):
                last_error = (
                    f"{label}_generation_empty:{exc}"
                    if label
                    else f"generation_empty:{exc}"
                )
                retry_reasons.append("generation_empty_or_truncated")
                if steps is not None:
                    steps.append(
                        AgentStep(
                            step=len(steps) + 1,
                            raw=last_raw,
                            status="error",
                            thought=str(exc)[:200],
                        )
                    )
                if attempt < effective_max_attempts:
                    _log.warning(
                        "%s empty/truncated generation on attempt %d; retrying once: %s",
                        label or "structured_json",
                        attempt,
                        exc,
                    )
                    empty_msg = (
                        empty_retry_prompt.strip()
                        if empty_retry_prompt
                        else (
                            "Your previous response was empty or truncated. "
                            "Return ONLY one concise valid JSON object matching the required schema."
                        )
                    )
                    current_messages = [
                        *current_messages,
                        {"role": "assistant", "content": "(truncated)"},
                        {"role": "user", "content": empty_msg},
                    ]
                    continue
                return StructuredJsonResult(
                    ok=False,
                    value=None,
                    raw=last_raw,
                    attempts=attempt,
                    error=last_error,
                    error_kind="empty",
                    exception=exc,
                    messages=current_messages,
                    retry_reasons=retry_reasons,
                )

            _log.warning(
                "%s model call failed on attempt %d: %s",
                label or "structured_json",
                attempt,
                exc,
            )
            if steps is not None:
                steps.append(
                    AgentStep(
                        step=len(steps) + 1,
                        raw=last_raw,
                        status="error",
                        thought=str(exc)[:200],
                    )
                )
            err_msg = f"{label}_error:{exc}" if label else f"llm_error:{exc}"
            return StructuredJsonResult(
                ok=False,
                value=None,
                raw=last_raw,
                attempts=attempt,
                error=err_msg,
                error_kind="exception",
                exception=exc,
                messages=current_messages,
                retry_reasons=retry_reasons,
            )

        parsed = _first_json_object(last_raw or "")
        is_valid, payload_or_err = validator(parsed)
        if is_valid:
            return StructuredJsonResult(
                ok=True,
                value=payload_or_err,
                raw=last_raw,
                attempts=attempt,
                error="",
                error_kind="",
                exception=None,
                messages=current_messages,
                retry_reasons=retry_reasons,
            )

        err_tag = str(payload_or_err or "invalid_payload")
        last_error = err_tag
        retry_reasons.append(err_tag)
        if on_invalid is not None:
            on_invalid(attempt, err_tag, parsed)
        if steps is not None:
            steps.append(
                AgentStep(
                    step=len(steps) + 1,
                    raw=last_raw,
                    status="invalid",
                    thought=(f"{label}_{err_tag}" if label else err_tag),
                )
            )
        if attempt < effective_max_attempts:
            _log.info(
                "%s invalid (%s) on attempt %d; retrying once",
                label or "structured_json",
                err_tag,
                attempt,
            )
            if callable(invalid_retry_prompt):
                retry_msg = invalid_retry_prompt(err_tag, parsed)
            elif isinstance(invalid_retry_prompt, str) and invalid_retry_prompt.strip():
                retry_msg = (
                    f"Your previous reply was invalid ({err_tag}). "
                    f"{invalid_retry_prompt.strip()}"
                )
            else:
                retry_msg = (
                    f"Your previous reply was invalid ({err_tag}). "
                    "Return ONLY one valid JSON object matching the required schema."
                )
            current_messages = [
                *current_messages,
                {
                    "role": "assistant",
                    "content": last_raw[:600] if last_raw else "(empty)",
                },
                {"role": "user", "content": retry_msg},
            ]

    final_err = (
        f"{label}_{last_error}"
        if (label and not last_error.startswith(f"{label}_"))
        else last_error
    )
    return StructuredJsonResult(
        ok=False,
        value=None,
        raw=last_raw,
        attempts=effective_max_attempts,
        error=final_err,
        error_kind="invalid",
        exception=None,
        messages=current_messages,
        retry_reasons=retry_reasons,
    )


__all__ = [
    "StructuredJsonResult",
    "call_llm_model",
    "invoke_structured_json",
]
