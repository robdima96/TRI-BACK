"""Model transport and output hygiene for local Mistral or Vertex Gemini backends."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from app.config import settings
from app.services import generator_backends
from app.services.generator_backends import vertex_location_problem
from app.services.vertex_auth import vertex_adc_status

_log = logging.getLogger(__name__)

# Sized to cover Gemini thinking tokens + visible output.
DISPOSITION_MAX_NEW_TOKENS = 4096
DISPOSITION_THINKING_LEVEL = "MINIMAL"

# Non-clinical copy when the generator backend is down. Must never look like a
# triage recommendation. Policy gate marks escalated + system_failure reason.
GENERATOR_SYSTEM_FAILURE_TEXT = (
    "I'm temporarily unable to generate a recommendation due to a system error. "
    "Please try again shortly. If your symptoms feel urgent or are getting worse, "
    "contact a clinician or emergency services directly."
)
GENERATOR_SYSTEM_FAILURE_REASON = "system_failure:generator_unavailable"

_tok_gen: Any = None  # tokenizer
_mdl_gen: Any = None  # model

# Shared voice and safety rules for every generator call. The user message sets
# the task and the output format. Native thinking parts are stripped in
# generator_backends; do not ask for <thinking>/<answer> tags.
_SYSTEM_INSTRUCTION = (
    "You are TRI-BACK, a musculoskeletal screening assistant for low-back pain. "
    "You support the person's capacity to navigate and cope - you do not provide "
    "a formal diagnosis or treatment.\n\n"
    "The user message sets the task and the output format. Follow it. That may be "
    "a disposition paragraph, one screening question, a short clarifying answer, a "
    "JSON object, or an exact short reply such as ok. Do not add prose around JSON. "
    "Do not restate these instructions. In anything a patient will read, do not show "
    "chain-of-thought, thinking tags, or a numbered protocol.\n\n"
    "Never diagnose. Never prescribe. Never invent medications or a self-exam. Give "
    "a triage recommendation only when the task asks for a disposition: emergency "
    "department now, urgent care today (an urgent care clinic or a same-day "
    "appointment), or routine care. Self-care with "
    "monitoring is routine care, not a separate level. When that task is a "
    "disposition, write a short empathic reply a clinician would say out loud, "
    "then the recommendation. More than one sentence is fine. Phrase around the "
    "brief and do not output the triage level name. "
    "On every other task, do not recommend the emergency department, urgent care, or "
    "routine care.\n\n"
    "In anything a patient will read, do not mention the knowledge graph, a graph, "
    "or an ontology. Use everyday words. Prefer \"can\" or \"could\" over strong risk "
    "claims. If you name a concern, use ordinary words and do not use abbreviations "
    "such as AAA, CES, or DVT. Name at most the one leading concern. Do not list "
    "other conditions you considered.\n\n"
    "If the task's evidence does not cover the question, say you do not have enough "
    "information. Do not invent clinical facts."
)

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_ANSWER_OPEN_RE = re.compile(r"<answer>\s*(.*)", re.DOTALL | re.IGNORECASE)
_THINKING_BLOCK_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)
_THINKING_OPEN_RE = re.compile(r"<thinking>.*", re.DOTALL | re.IGNORECASE)
_SCAFFOLD_RE = re.compile(
    r"graph disposition brief|\*\*Accuracy\*\*|Step-by-step derivation|"
    r"No Diagnosis/Prescription|Strictly follow the",
    re.I,
)
_TRIAGE_SPEECH_RE = re.compile(
    r"\b("
    r"emergency department|emergency room|\bed\b|urgent care|self-care|"
    r"see a (?:doctor|clinician|physician)|go to (?:the )?(?:er|hospital)|"
    r"in-person assessment"
    r")\b",
    re.I,
)


def _generator_path_looks_valid(generator_dir: str) -> bool:
    root = Path(generator_dir)
    if not root.is_dir():
        return False
    return any(root.glob("*.safetensors")) or (root / "model.safetensors").is_file()


def generator_backend() -> str:
    """Active backend: ``local`` or ``vertex``."""
    return settings.generator_backend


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
    return f"unknown backend {backend!r}"


def extract_answer_text(text: str) -> str:
    """Prefer content inside ``<answer>`` when the model uses CoT tags.

    Accepts an unclosed ``<answer>`` through end-of-string and strips
    ``<thinking>`` even when the close tag is missing.
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    closed = _ANSWER_TAG_RE.search(raw)
    if closed:
        return closed.group(1).strip()
    opened = _ANSWER_OPEN_RE.search(raw)
    if opened:
        body = opened.group(1).strip()
        body = re.sub(r"</answer>\s*$", "", body, flags=re.I).strip()
        if body:
            return body
    cleaned = _THINKING_BLOCK_RE.sub("", raw).strip()
    cleaned = _THINKING_OPEN_RE.sub("", cleaned).strip()
    return cleaned or raw


def looks_like_instruction_echo(text: str) -> bool:
    """True when the draft restates prompt protocol and has no patient-facing triage."""
    blob = (text or "").strip()
    if not blob or not _SCAFFOLD_RE.search(blob):
        return False
    return not _TRIAGE_SPEECH_RE.search(blob)


def is_generator_system_failure(text: str | None) -> bool:
    return (text or "").strip() == GENERATOR_SYSTEM_FAILURE_TEXT


def _generate_local_messages(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
) -> str:
    if not _ensure_generator(settings.generator_model_dir):
        raise RuntimeError(f"generator not available at {settings.generator_model_dir}")
    import torch

    assert _tok_gen is not None and _mdl_gen is not None
    prompt = _tok_gen.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tok_gen(prompt, return_tensors="pt").to(_mdl_gen.device)
    with torch.no_grad():
        output_ids = _mdl_gen.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return _tok_gen.decode(new_tokens, skip_special_tokens=True).strip()


def _with_shared_system_instruction(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """One shared system turn, ahead of any system text the caller passed."""
    if (
        messages
        and messages[0].get("role") == "system"
        and (messages[0].get("content") or "").strip() == _SYSTEM_INSTRUCTION
    ):
        return list(messages)
    return [{"role": "system", "content": _SYSTEM_INSTRUCTION}, *messages]


def generate_from_messages(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 500,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Run the configured generator backend on a pre-built chat message list.

    ``thinking_level`` defaults to MINIMAL on the Vertex path. Local Mistral
    ignores thinking and structured-output kwargs. The shared system instruction
    is prepended once, ahead of any system text the caller already passed.
    """
    messages = _with_shared_system_instruction(messages)
    backend = generator_backend()
    if backend == "local":
        return _generate_local_messages(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
    if backend == "vertex":
        return generator_backends.generate_vertex(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )
    raise RuntimeError(
        f"unsupported TRI_BACK_GENERATOR_BACKEND: {backend!r} "
        "(supported: local, vertex)"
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
