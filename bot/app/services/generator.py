"""Model transport for local Mistral, Vertex Gemini, or OpenAI-compatible backends."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import settings
from app.services import generator_backends
from app.services.generator_backends import (
    GenerationEmptyError,
    GenerationTruncatedError,
    _is_max_tokens_finish,
    bumped_output_tokens,
    current_turn_schema_mode,
    vertex_location_problem,
)
from app.services.vertex_auth import mint_adc_bearer_token, vertex_adc_status

_log = logging.getLogger(__name__)

# Sized to cover Gemini thinking tokens + visible output.
DISPOSITION_MAX_NEW_TOKENS = 4096

# Non-clinical copy when the generator backend is down. Must never look like a
# triage recommendation. Policy gate keeps escalated=False and sets system_failure reason.
GENERATOR_SYSTEM_FAILURE_TEXT = (
    "I'm temporarily unable to generate a recommendation due to a system error. "
    "Please try again shortly. If your symptoms feel urgent or are getting worse, "
    "contact a clinician or emergency services directly."
)
GENERATOR_SYSTEM_FAILURE_REASON = "system_failure:generator_unavailable"

_tok_gen: Any = None  # tokenizer
_mdl_gen: Any = None  # model


def default_system_instruction() -> str:
    """Return the active default DomainPack's shared system instruction."""
    from app.domains import get_domain_pack

    return get_domain_pack().load_system_instruction()


def _generator_path_looks_valid(generator_dir: str) -> bool:
    root = Path(generator_dir)
    if not root.is_dir():
        return False
    return any(root.glob("*.safetensors")) or (root / "model.safetensors").is_file()


def generator_backend() -> str:
    """Active backend: ``local``, ``vertex``, or ``openai_compat``."""
    return settings.generator_backend


def effective_decoding_metadata(
    *,
    effective_schema_mode: str | None = None,
) -> dict[str, Any]:
    """Return auditable decoding provenance for the active generator configuration.

    Never includes API keys, bearer tokens, or endpoint URLs.
    """
    backend = generator_backend()
    if backend in ("openai_compat", "local"):
        temperature_sent = True
    elif backend == "vertex":
        temperature_sent = bool(settings.vertex_send_temperature)
    else:
        temperature_sent = False

    if backend == "vertex":
        thinking_config = str(settings.thinking_level or "")
    elif backend == "openai_compat":
        if settings.openai_enable_thinking is False:
            thinking_config = "disabled"
        elif settings.openai_enable_thinking is True:
            thinking_config = "enabled"
        else:
            thinking_config = "default"
    else:
        thinking_config = "none"

    schema_mode = (
        str(effective_schema_mode)
        if effective_schema_mode is not None
        else current_turn_schema_mode()
    )
    eff_temp = (
        float(settings.generator_temperature)
        if settings.generator_temperature is not None
        else None
    )
    return {
        "generator_backend": str(backend or ""),
        "generator_model": str(settings.generator_model or ""),
        "effective_temperature": eff_temp,
        "temperature_sent": temperature_sent,
        "thinking_config": thinking_config,
        "openai_enable_thinking": settings.openai_enable_thinking,
        "openai_strict_schema": bool(settings.openai_strict_schema),
        "effective_schema_mode": schema_mode,
        "generator_seed": settings.generator_seed,
    }


def _openai_compat_adc_ready() -> tuple[bool, str]:
    adc_ok, adc_detail = vertex_adc_status()
    if not adc_ok:
        return False, adc_detail
    try:
        mint_adc_bearer_token()
    except Exception as exc:
        return False, f"ADC bearer token mint failed ({type(exc).__name__})"
    return True, adc_detail


def generator_model_configured() -> bool:
    """True when the selected backend has the credentials or weights it needs."""
    backend = generator_backend()
    if backend == "local":
        return _generator_path_looks_valid(settings.generator_model_dir)
    if backend == "vertex":
        if not (settings.vertex_project_id and settings.vertex_location):
            return False
        if vertex_location_problem(settings.vertex_location):
            return False
        adc_ok, _ = vertex_adc_status()
        return adc_ok
    if backend == "openai_compat":
        if not (
            (settings.openai_base_url or "").strip()
            and (settings.generator_model or "").strip()
        ):
            return False
        if (settings.openai_auth or "api_key").strip().lower() == "adc":
            ok, _ = _openai_compat_adc_ready()
            return ok
        return True
    return False


def generator_status_detail() -> str:
    """Human-readable generator readiness for ``/ready``."""
    backend = generator_backend()
    if backend == "local":
        if _generator_path_looks_valid(settings.generator_model_dir):
            return f"ok (local: {settings.generator_model_dir})"
        return f"no safetensors under {settings.generator_model_dir}"
    if backend == "vertex":
        if not (settings.vertex_project_id and settings.vertex_location):
            return "TRI_BACK_VERTEX_PROJECT_ID or TRI_BACK_VERTEX_LOCATION not set"
        location_problem = vertex_location_problem(settings.vertex_location)
        if location_problem:
            return location_problem
        adc_ok, adc_detail = vertex_adc_status()
        base = (
            f"vertex: {settings.generator_model} @ "
            f"{settings.vertex_project_id}/{settings.vertex_location}"
        )
        if adc_ok:
            return f"ok ({base}; {adc_detail})"
        return f"{adc_detail} [{base}]"
    if backend == "openai_compat":
        if not (settings.openai_base_url or "").strip():
            return "TRI_BACK_OPENAI_BASE_URL not set"
        if not (settings.generator_model or "").strip():
            return "TRI_BACK_GENERATOR_MODEL not set"
        auth_mode = (settings.openai_auth or "api_key").strip().lower()
        base = f"openai_compat: {settings.generator_model} @ {settings.openai_base_url}"
        if auth_mode == "adc":
            adc_ok, adc_detail = _openai_compat_adc_ready()
            if adc_ok:
                return f"ok ({base}; auth=adc; {adc_detail})"
            return f"{adc_detail} [{base}; auth=adc]"
        return f"ok ({base})"
    return f"unknown backend {backend!r}"


def is_generator_system_failure(text: str | None) -> bool:
    return (text or "").strip() == GENERATOR_SYSTEM_FAILURE_TEXT


def _ends_with_eos(last_token: Any, eos_id: Any) -> bool:
    if eos_id is None:
        return False
    last_int = int(last_token)
    if isinstance(eos_id, (list, tuple, set)):
        return any(last_int == int(eid) for eid in eos_id)
    return last_int == int(eos_id)


def _generate_local_messages(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    response_mime_type: str | None = None,
) -> str:
    if not _ensure_generator(settings.generator_model_dir):
        raise RuntimeError(f"generator not available at {settings.generator_model_dir}")
    import torch

    assert _tok_gen is not None and _mdl_gen is not None
    normalized_messages = generator_backends.normalize_system_messages(messages)
    prompt = _tok_gen.apply_chat_template(
        normalized_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tok_gen(prompt, return_tensors="pt").to(_mdl_gen.device)
    eos_id = getattr(_tok_gen, "eos_token_id", None)

    def _run_once(output_tokens: int) -> str:
        with torch.no_grad():
            output_ids = _mdl_gen.generate(
                **inputs,
                max_new_tokens=output_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        decoded = _tok_gen.decode(new_tokens, skip_special_tokens=True).strip()
        hit_limit = (
            len(new_tokens) > 0
            and len(new_tokens) >= output_tokens
            and not _ends_with_eos(new_tokens[-1], eos_id)
        )
        if not decoded and hit_limit:
            raise GenerationEmptyError(
                "generation_empty: local hit MAX_TOKENS",
                finish_reason="MAX_TOKENS",
            )
        if decoded and hit_limit and response_mime_type == "application/json":
            _log.warning(
                "local generator candidate truncated at max_new_tokens=%d text_len=%d",
                output_tokens,
                len(decoded),
            )
            raise GenerationTruncatedError(
                "generation_truncated: local hit MAX_TOKENS",
                finish_reason="MAX_TOKENS",
            )
        return decoded

    try:
        return _run_once(max_new_tokens)
    except (GenerationEmptyError, GenerationTruncatedError) as exc:
        bumped = bumped_output_tokens(max_new_tokens)
        if _is_max_tokens_finish(exc.finish_reason) and bumped is not None:
            _log.warning(
                "local generate hit MAX_TOKENS at max_new_tokens=%d; "
                "retrying with max_new_tokens=%d",
                max_new_tokens,
                bumped,
            )
            return _run_once(bumped)
        raise


def _with_shared_system_instruction(
    messages: list[dict[str, str]],
    *,
    system_instruction: str | None = None,
) -> list[dict[str, str]]:
    """One shared system turn, ahead of any system text the caller passed."""
    instruction = (
        system_instruction
        if system_instruction is not None
        else default_system_instruction()
    ).strip()
    if not instruction:
        return list(messages)
    if (
        messages
        and messages[0].get("role") == "system"
        and (messages[0].get("content") or "").strip() == instruction
    ):
        return list(messages)
    return [{"role": "system", "content": instruction}, *messages]


def generate_from_messages(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 500,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
    system_instruction: str | None = None,
) -> str:
    """Run the configured generator backend on a pre-built chat message list.

    ``thinking_level`` defaults to MINIMAL on the Vertex path. Local Mistral
    ignores thinking and schema kwargs (using ``response_mime_type`` only for
    JSON truncation detection). The domain pack's shared system instruction is
    prepended once, ahead of any system text the caller already passed.
    """
    messages = _with_shared_system_instruction(
        messages,
        system_instruction=system_instruction,
    )
    eff_temperature = (
        float(settings.generator_temperature)
        if settings.generator_temperature is not None
        else float(temperature)
    )
    backend = generator_backend()
    if backend == "local":
        return _generate_local_messages(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=eff_temperature,
            response_mime_type=response_mime_type,
        )
    if backend == "vertex":
        return generator_backends.generate_vertex(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=eff_temperature,
            thinking_level=thinking_level,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )
    if backend == "openai_compat":
        return generator_backends.generate_openai_compat(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=eff_temperature,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )
    raise RuntimeError(
        f"unsupported TRI_BACK_GENERATOR_BACKEND: {backend!r} "
        "(supported: local, vertex, openai_compat)"
    )


def _ensure_generator(generator_dir: str) -> bool:
    global _tok_gen, _mdl_gen
    if _mdl_gen is not None and _tok_gen is not None:
        return True
    root = Path(generator_dir)
    if not root.is_dir():
        return False
    st = any(root.glob("*.safetensors")) or (root / "model.safetensors").is_file()
    if not st:
        return False
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = str(root.resolve())
    _tok_gen = AutoTokenizer.from_pretrained(p, local_files_only=True)
    _mdl_gen = AutoModelForCausalLM.from_pretrained(
        p,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    return True
