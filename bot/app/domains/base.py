"""Declarative clinical DomainPack contract (HPI slots, rules, prompts, KG & RAG paths)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_HTML_COMMENT_HEADER_RE = re.compile(r"^\s*<!--[\s\S]*?-->\s*")

# mtime cache: resolved_path_str -> (mtime_ns, size, stripped_text)
_PROMPT_FILE_CACHE: dict[str, tuple[int, int, str]] = {}


def load_prompt_file(path: Path) -> str:
    """Load a prompt markdown file, stripping any leading HTML comment block.

    Cached by ``(mtime_ns, size)`` so live prompt edits take effect immediately
    without restarting the process.
    """
    target = path.resolve()
    key = str(target)
    stat = target.stat()
    cached = _PROMPT_FILE_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    raw = target.read_text(encoding="utf-8")
    stripped = _HTML_COMMENT_HEADER_RE.sub("", raw, count=1).strip()
    _PROMPT_FILE_CACHE[key] = (stat.st_mtime_ns, stat.st_size, stripped)
    return stripped


def clear_prompt_cache() -> None:
    """Clear cached domain prompt file contents (useful in tests)."""
    _PROMPT_FILE_CACHE.clear()


@dataclass(frozen=True)
class HpiSlotSpec:
    """Single canonical HPI intake slot definition for a clinical domain."""

    name: str
    label: str
    ner_labels: frozenset[str]
    intake_brief: str
    rephrase_hint: str = ""


@dataclass(frozen=True)
class ThresholdRule:
    """Deterministic numeric/wording threshold gate for a KG factor."""

    factor: str
    kind: Literal["age", "pain_scale"] | str
    threshold: float | int
    comparator: Literal[">", ">=", "<", "<="]
    slot: str = ""
    affirm_word_pattern: str = ""
    deny_word_pattern: str = ""
    description: str = ""

    def matches_value(self, value: float | int) -> bool:
        if self.comparator == ">":
            return value > self.threshold
        if self.comparator == ">=":
            return value >= self.threshold
        if self.comparator == "<":
            return value < self.threshold
        if self.comparator == "<=":
            return value <= self.threshold
        raise ValueError(f"Unsupported threshold comparator: {self.comparator!r}")


@dataclass(frozen=True)
class EntailmentRule:
    """Deterministic factor entailment rule (e.g. bilateral -> unilateral neuro deficit)."""

    source_factor: str
    implied_factor: str
    reverse_denial: bool = True


@dataclass(frozen=True)
class DomainPack:
    """Declarative bundle of clinical config, HPI slots, rules, prompts, KG & RAG paths."""

    # Identity & UX
    id: str
    assistant_name: str
    domain_label: str
    symptom_text: str
    intro_message: str
    default_condition: str
    preferred_body_parts: tuple[str, ...] = ()
    ontology_conditions_note: str = ""

    # KG pack
    graph_csv: Path = field(default_factory=Path)
    graph_factors: Path = field(default_factory=Path)
    graph_inventory: Path = field(default_factory=Path)
    graph_version: str = ""
    time_critical_conditions: tuple[str, ...] = ()
    other_high_acuity_conditions: tuple[str, ...] = ()

    # RAG pack
    chroma_collections: tuple[str, ...] = ()
    primary_collections: tuple[str, ...] = ()
    lexical_stopwords: frozenset[str] = frozenset()
    kb_dir: Path | None = None

    # Prompts
    system_instruction_path: Path | None = None
    step1_prompt_addendum_path: Path | None = None
    step2_framework_path: Path | None = None
    step2_guidance_path: Path | None = None
    clarification_stopwords: frozenset[str] = frozenset()

    # HPI slots
    hpi_slots: tuple[HpiSlotSpec, ...] = ()

    # Deterministic domain rules
    threshold_rules: tuple[ThresholdRule, ...] = ()
    entailment_rules: tuple[EntailmentRule, ...] = ()
    intrinsically_negative_factors: frozenset[str] = frozenset()
    banned_abbreviations: Mapping[str, str] = field(default_factory=dict)
    safety_net_cues: tuple[str, ...] = ()
    symptom_change_cues: tuple[str, ...] = ()
    warmup_probes: Mapping[str, str] = field(default_factory=dict)

    @property
    def assumes_symptom(self) -> bool:
        return bool(self.symptom_text.strip())

    @property
    def mechanical_condition(self) -> str:
        """Backward-friendly alias for ``default_condition``."""
        return self.default_condition

    @property
    def hpi_slot_names(self) -> tuple[str, ...]:
        return tuple(slot.name for slot in self.hpi_slots)

    def hpi_slot_spec(self, name: str) -> HpiSlotSpec | None:
        want = (name or "").strip().casefold()
        for spec in self.hpi_slots:
            if spec.name.casefold() == want:
                return spec
        return None

    def load_system_instruction(self) -> str:
        if self.system_instruction_path is None:
            return ""
        return load_prompt_file(self.system_instruction_path)

    def load_step1_addendum(self) -> str:
        if self.step1_prompt_addendum_path is None:
            return ""
        return load_prompt_file(self.step1_prompt_addendum_path)

    def load_step2_framework(self) -> str:
        if self.step2_framework_path is None:
            return ""
        return load_prompt_file(self.step2_framework_path)

    def load_step2_guidance(self) -> str:
        if self.step2_guidance_path is None:
            return ""
        return load_prompt_file(self.step2_guidance_path)
