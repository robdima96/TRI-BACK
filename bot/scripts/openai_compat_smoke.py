#!/usr/bin/env python3
"""Smoke-test an OpenAI-compatible chat completions endpoint via ``generate_openai_compat``.

Supports both static API key (``--auth api_key``) and Vertex ADC bearer auth
(``--auth adc``), structured JSON output, ``chat_template_kwargs`` thinking
controls, uniform temperature/seed overrides, and native + tokenizer-invariant
usage reporting. Never prints bearer tokens or API keys.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_BOT_ROOT = Path(__file__).resolve().parents[1]
if str(_BOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOT_ROOT))

_SMOKE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "status": {"type": "STRING"},
        "note": {"type": "STRING"},
    },
    "required": ["status", "note"],
}


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in ("", "none", "unset", "default"):
        return None
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {raw!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (default: TRI_BACK_OPENAI_BASE_URL from .env)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id (default: TRI_BACK_GENERATOR_MODEL from .env)",
    )
    parser.add_argument(
        "--auth",
        choices=("api_key", "adc"),
        default=None,
        help="Auth mode (default: TRI_BACK_OPENAI_AUTH from .env)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP timeout in seconds (default: TRI_BACK_OPENAI_TIMEOUT_SEC)",
    )
    parser.add_argument(
        "--enable-thinking",
        default=None,
        help="Optional chat_template_kwargs.enable_thinking override (true/false/none)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional uniform decoding temperature override",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic seed override",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Output token budget for the smoke call (default: 128)",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Reply with a JSON object containing keys 'status' (set to 'ok') "
            "and 'note' (a brief 3-word confirmation)."
        ),
        help="User prompt for the structured JSON test call",
    )
    args = parser.parse_args()

    from app.config import _normalize_openai_auth, settings
    from app.services.generator_backends import (
        begin_turn_usage,
        current_turn_schema_mode,
        current_turn_usage,
        end_turn_usage,
        generate_openai_compat,
    )

    if args.base_url:
        settings.openai_base_url = args.base_url.strip()
    if args.model:
        settings.generator_model = args.model.strip()
    if args.auth:
        settings.openai_auth = _normalize_openai_auth(args.auth)
    if args.timeout is not None:
        settings.openai_timeout_sec = float(args.timeout)
    if args.enable_thinking is not None:
        settings.openai_enable_thinking = _parse_optional_bool(args.enable_thinking)
    if args.temperature is not None:
        settings.generator_temperature = float(args.temperature)
    if args.seed is not None:
        settings.generator_seed = int(args.seed)

    if not (settings.openai_base_url or "").strip():
        print(
            "TRI_BACK_OPENAI_BASE_URL is not set (pass --base-url or set in bot/.env).",
            file=sys.stderr,
        )
        return 1

    print("=== OpenAI-compatible smoke test ===")
    print(f"Model: {settings.generator_model}")
    print(f"Auth mode: {settings.openai_auth}")
    print(f"Timeout (s): {settings.openai_timeout_sec}")
    print(f"Enable thinking: {settings.openai_enable_thinking}")
    print(f"Temperature override: {settings.generator_temperature}")
    print(f"Seed: {settings.generator_seed}")

    messages = [
        {
            "role": "system",
            "content": "You are a JSON smoke-test responder. Output only valid JSON.",
        },
        {"role": "user", "content": args.prompt},
    ]

    started = time.perf_counter()
    begin_turn_usage()
    raw_text = ""
    usage: dict[str, int] | None = None
    schema_mode = ""
    try:
        raw_text = generate_openai_compat(
            messages,
            max_new_tokens=args.max_tokens,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_SMOKE_SCHEMA,
            schema_name="openai_compat_smoke",
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"HTTP/call status: FAIL ({type(exc).__name__})", file=sys.stderr)
        print(f"Latency (s): {elapsed:.3f}", file=sys.stderr)
        return 1
    finally:
        usage = current_turn_usage()
        schema_mode = current_turn_schema_mode()
        end_turn_usage()

    elapsed = time.perf_counter() - started
    print("HTTP/call status: OK")
    print(f"Latency (s): {elapsed:.3f}")
    print(f"Effective schema mode: {schema_mode or 'unknown'}")

    parse_ok = False
    parsed: Any = None
    try:
        parsed = json.loads(raw_text)
        parse_ok = isinstance(parsed, dict)
    except json.JSONDecodeError:
        parse_ok = False
    print(f"JSON parse status: {'OK' if parse_ok else 'FAIL'}")

    u = usage or {}
    print(
        "Native tokens: "
        f"prompt={u.get('prompt_tokens', 0)} "
        f"output={u.get('output_tokens', 0)} "
        f"reasoning={u.get('reasoning_tokens', 0)} "
        f"total={u.get('total_tokens', 0)}"
    )
    print(
        "Tokenizer-invariant: "
        f"calls={u.get('calls', 0)} "
        f"prompt_chars={u.get('prompt_chars', 0)} "
        f"output_chars={u.get('output_chars', 0)}"
    )
    if parse_ok:
        print(f"Parsed keys: {sorted(parsed.keys())}")
        print("=== SUCCESS ===")
        return 0
    print("Parsed output was not a JSON object.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
