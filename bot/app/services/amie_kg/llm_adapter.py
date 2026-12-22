"""Shared structured-JSON LLM adapter for AMIE Steps 1, 2, and 3."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from app.config import settings
from app.services.generator import generate_from_messages, generator_model_configured

_REAL_GENERATE_FROM_MESSAGES = generate_from_messages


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


__all__ = ["call_llm_model"]
