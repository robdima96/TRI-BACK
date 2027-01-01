"""Arm 2: structured stepwise clinical reasoning from verbatim Step 2 LLM thoughts.

Prefers pre-built ``reasoning_steps`` emitted by the bot (sourced directly from
verbatim per-turn Step 2 ``decide_thought`` outputs), hydrates verbatim
``decide_thought`` steps from ``intake_history`` + final ``decide_thought`` /
``agent_triage_reason`` for saved sessions, and falls back deterministically to
minimal trace summaries only when no LLM reasoning outputs exist. Never emits
``Next step & reminder``, raw checklist dumps, chunk IDs, or raw graph edge strings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from tri_back_study_app.graph.schemas import (
    ConditionTraversal,
    GraphTraversalTrace,
    TraversalStep,
)
from tri_back_study_app.graph.v6_lookup import citations_for_factor
from tri_back_study_app.models.chat_types import (
    ReasoningStepItem,
    normalize_reasoning_steps,
)

_MAX_CONDITIONS = 3
_MAX_RATIONALE_PER_CONDITION = 2
_MAX_STEPS = 15
_DROPPED_STEP_TITLES = frozenset({"next step & reminder", "next step and reminder"})

_REL_PHRASE = {
    "RISK_FACTOR_FOR": "increases risk for",
    "ASSOCIATED_WITH": "is associated with",
    "SUGGESTIVE_OF": "is suggestive of",
    "TRIGGER_FOR": "can trigger concern for",
    "CONTRIBUTES_TO": "contributes to",
    "CONFIRM_AGAINST": "is checked alongside",
}

_CHUNK_ID_NOTE = re.compile(r"^r_\d+", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<!\d)(?<=[.!?])\s+")
_NUMBERED_PREFIX = re.compile(r"^\s*\d+\.\s*")
_THIRD_PERSON_PATIENT = re.compile(
    r"\b(?:the\s+patient|patient)\s+(?:reports|reported|states|stated|has|had|denies|denied)\b",
    re.I,
)


def _join_and(parts: list[str]) -> str:
    items = [p for p in parts if p]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _truncate_words(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    clipped = text[: max_len - 3].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,;:-")
    return clipped + "..."


def _first_clean_sentence(text: str, *, max_len: int = 210) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return ""
    if _CHUNK_ID_NOTE.match(cleaned) or "-[" in cleaned:
        return ""
    if _THIRD_PERSON_PATIENT.search(cleaned):
        return ""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(cleaned) if p.strip()]
    first = parts[0] if parts else cleaned
    return _truncate_words(first, max_len)


def _plain_evidence_note(step: TraversalStep) -> str | None:
    """Prefer prose evidence notes over technical traversal artifacts."""
    if step.action != "evidence_link":
        return None
    note = (step.note or "").strip()
    if not note or _CHUNK_ID_NOTE.match(note):
        return None
    if "-[" in note:
        return None
    return _truncate_words(note.rstrip(), 180)


def _plain_path_link(step: TraversalStep) -> str | None:
    if step.action not in ("traverse_direct", "traverse_mediated"):
        return None
    if not step.factor or not step.condition:
        return None
    rel = _REL_PHRASE.get((step.relationship or "").upper(), "relates to")
    if (
        step.mediator
        and step.action == "traverse_mediated"
        and step.factor != step.mediator
    ):
        return (
            f"{step.factor} {rel} {step.condition} "
            f"(pathway involves {step.mediator})."
        )
    return f"{step.factor} {rel} {step.condition}."


def _v6_rationale_pieces(
    factors: Sequence[str],
    condition: str,
    *,
    trace_nodes: Sequence[Any] = (),
    max_pieces: int = _MAX_RATIONALE_PER_CONDITION,
) -> list[str]:
    """Pull 1-2 clean first-sentence rationales from trace citations or v6 CSV."""
    pieces: list[str] = []
    seen: set[str] = set()
    cond_cf = (condition or "").strip().casefold()

    def _try_add(raw_text: str) -> None:
        sentence = _first_clean_sentence(raw_text)
        if not sentence:
            return
        key = sentence.casefold()
        if key not in seen:
            seen.add(key)
            pieces.append(sentence)

    # First prefer citations already attached onto matching Factor nodes.
    factor_cf_set = {f.strip().casefold() for f in factors if f}
    for node in trace_nodes:
        if getattr(node, "label", "") != "Factor":
            continue
        if (getattr(node, "name", "") or "").strip().casefold() not in factor_cf_set:
            continue
        props = getattr(node, "properties", None) or {}
        for cit in props.get("citations") or ():
            if not isinstance(cit, Mapping):
                continue
            cit_cond = str(cit.get("condition") or "").strip().casefold()
            if cond_cf and cit_cond and cit_cond != cond_cf:
                continue
            _try_add(str(cit.get("chunk_string") or ""))
            if len(pieces) >= max_pieces:
                return pieces

    # Fall back to v6 CSV lookup for legacy traces.
    for factor in factors:
        if not factor:
            continue
        for cit in citations_for_factor(factor, condition or None):
            _try_add(str(cit.get("chunk_string") or ""))
            if len(pieces) >= max_pieces:
                return pieces
    return pieces


def _condition_rationale(
    traversal: ConditionTraversal,
    *,
    prefer_v6: bool = True,
) -> str:
    """1-2 plain-English reasons why this condition fits the conversation."""
    pieces: list[str] = []
    seen: set[str] = set()

    for step in traversal.steps:
        note = _plain_evidence_note(step)
        if note and note.casefold() not in seen:
            seen.add(note.casefold())
            pieces.append(note)
        if len(pieces) >= _MAX_RATIONALE_PER_CONDITION:
            break

    if prefer_v6 and len(pieces) < _MAX_RATIONALE_PER_CONDITION:
        v6_pieces = _v6_rationale_pieces(
            traversal.supporting_factors,
            traversal.condition,
            trace_nodes=traversal.nodes,
            max_pieces=_MAX_RATIONALE_PER_CONDITION - len(pieces),
        )
        for item in v6_pieces:
            if item.casefold() not in seen:
                seen.add(item.casefold())
                pieces.append(item)

    if len(pieces) < _MAX_RATIONALE_PER_CONDITION:
        for step in traversal.steps:
            link = _plain_path_link(step)
            if link and link.casefold() not in seen:
                if (
                    traversal.supporting_factors
                    and step.factor
                    and step.factor not in traversal.supporting_factors
                ):
                    continue
                seen.add(link.casefold())
                pieces.append(link)
            if len(pieces) >= _MAX_RATIONALE_PER_CONDITION:
                break

    if not pieces and traversal.supporting_factors:
        factors = _join_and(list(traversal.supporting_factors)[:4])
        return f"These details fit the typical pattern for {traversal.condition}: {factors}."
    if not pieces:
        return "Your reported features were reviewed against common low back pain patterns."
    return " ".join(pieces)


def _extract_denied_factors(
    traversal: ConditionTraversal | None,
    trace: GraphTraversalTrace | None,
) -> list[str]:
    denied: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        cleaned = (name or "").strip()
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            denied.append(cleaned)

    if traversal is not None:
        for step in traversal.steps or ():
            if step.action == "deny_factor" and step.factor:
                _add(step.factor)
        for node in traversal.nodes or ():
            if node.label == "Factor":
                pol = str((node.properties or {}).get("polarity") or "").strip().lower()
                if pol == "denied":
                    _add(node.name)

    if trace is not None:
        for node in trace.nodes or ():
            if node.label == "Factor":
                pol = str((node.properties or {}).get("polarity") or "").strip().lower()
                if pol == "denied":
                    _add(node.name)
    return denied


def _extract_asked_from_history(
    intake_history: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    asked: list[str] = []
    seen: set[str] = set()
    for entry in intake_history or ():
        if not isinstance(entry, Mapping):
            continue
        for raw in entry.get("asked_factors") or ():
            name = str(raw or "").strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                asked.append(name)
    return asked


def _is_dropped_title(title: str) -> bool:
    return " ".join((title or "").split()).strip().casefold() in _DROPPED_STEP_TITLES


def _extract_intake_decide_thought(entry: Mapping[str, Any]) -> str:
    direct = str(entry.get("decide_thought") or "").strip()
    if direct:
        return direct
    agent_trace = entry.get("agent_trace")
    if isinstance(agent_trace, Mapping):
        nested = str(agent_trace.get("decide_thought") or "").strip()
        if nested:
            return nested
        for step in agent_trace.get("steps") or ():
            if isinstance(step, Mapping) and str(step.get("status") or "") == "decide":
                thought = str(step.get("thought") or "").strip()
                if thought:
                    return thought
    return ""


def _steps_from_decide_thoughts(
    intake_history: Sequence[Mapping[str, Any]] | None,
    *,
    final_decide_thought: str = "",
    agent_triage_reason: str = "",
) -> list[dict[str, str]]:
    """Build verbatim stepwise reasoning cards from per-turn Step 2 ``decide_thought``s."""
    steps: list[dict[str, str]] = []
    seen_summaries: set[str] = set()

    for entry in intake_history or ():
        if not isinstance(entry, Mapping):
            continue
        thought = " ".join(_extract_intake_decide_thought(entry).split()).strip()
        if not thought:
            continue
        key = thought.casefold()
        if key in seen_summaries:
            continue
        seen_summaries.add(key)

        asked_factors = [
            str(f).strip() for f in (entry.get("asked_factors") or ()) if str(f).strip()
        ]
        asked_slots = [
            str(s).strip().replace("_", " ")
            for s in (entry.get("slots_being_asked") or ())
            if str(s).strip()
        ]
        if asked_factors:
            title = f"Checking {_join_and(asked_factors)}"
        elif asked_slots:
            title = f"Clarifying {_join_and(asked_slots)}"
        else:
            title = f"Step {len(steps) + 1}"
        steps.append({"title": title, "summary": thought})
        if len(steps) >= _MAX_STEPS - 1:
            break

    final_text = " ".join((final_decide_thought or "").split()).strip()
    if not final_text:
        final_text = " ".join((agent_triage_reason or "").split()).strip()
    if final_text and final_text.casefold() not in seen_summaries:
        steps.append({"title": "Final assessment", "summary": final_text})

    return steps[:_MAX_STEPS]


def _steps_from_trace_turn_reasons(
    trace: GraphTraversalTrace | None,
) -> list[dict[str, str]]:
    """Recover verbatim ``turn_reason`` steps attached onto trace Factor nodes."""
    if trace is None:
        return []
    nodes: list[Any] = []
    for traversal in trace.condition_traversals or ():
        nodes.extend(traversal.nodes or ())
    if not nodes:
        nodes.extend(trace.nodes or ())

    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for node in nodes:
        if getattr(node, "label", "") != "Factor":
            continue
        props = getattr(node, "properties", None) or {}
        reason = " ".join(str(props.get("turn_reason") or "").split()).strip()
        if not reason:
            continue
        try:
            turn_num = int(props.get("asked_turn") or props.get("first_turn") or 1)
        except (TypeError, ValueError):
            turn_num = 1
        key = reason.casefold()
        if key not in grouped:
            grouped[key] = {"turn": turn_num, "reason": reason, "factors": []}
            order.append(key)
        else:
            grouped[key]["turn"] = min(grouped[key]["turn"], turn_num)
        fac_name = str(getattr(node, "name", "") or "").strip()
        if fac_name and fac_name not in grouped[key]["factors"]:
            grouped[key]["factors"].append(fac_name)

    if not grouped:
        return []

    ordered_keys = sorted(order, key=lambda k: (grouped[k]["turn"], order.index(k)))
    steps: list[dict[str, str]] = []
    for key in ordered_keys[:_MAX_STEPS]:
        item = grouped[key]
        factors = item["factors"]
        title = f"Checking {_join_and(factors)}" if factors else f"Step {len(steps) + 1}"
        steps.append({"title": title, "summary": item["reason"]})
    return steps


def build_reasoning_steps(
    trace: GraphTraversalTrace | None,
    *,
    llm_steps: list[dict[str, str]] | None = None,
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    final_decide_thought: str = "",
    agent_triage_reason: str = "",
) -> list[dict[str, str]]:
    """Build structured stepwise reasoning cards for Arm 2.

    1. Prefers non-empty ``llm_steps`` (verbatim Step 2 ``decide_thought`` steps),
       filtering out any legacy ``Next step & reminder`` card.
    2. Hydrates verbatim Step 2 ``decide_thought`` steps from ``intake_history``
       plus ``final_decide_thought`` / ``agent_triage_reason``.
    3. Recovers verbatim ``turn_reason`` entries embedded on trace Factor nodes.
    4. Falls back deterministically only for legacy synthetic traces with no
       recorded LLM thoughts (without ``Next step & reminder``).
    """
    normalized_llm = [
        dict(item)
        for item in normalize_reasoning_steps(llm_steps, max_items=_MAX_STEPS)
        if not _is_dropped_title(item["title"])
    ]
    if normalized_llm:
        return normalized_llm

    decide_steps = _steps_from_decide_thoughts(
        intake_history,
        final_decide_thought=final_decide_thought,
        agent_triage_reason=agent_triage_reason,
    )
    if decide_steps:
        return decide_steps

    trace_reason_steps = _steps_from_trace_turn_reasons(trace)
    if trace_reason_steps:
        return trace_reason_steps

    asked_history = _extract_asked_from_history(intake_history)
    if trace is None:
        if not asked_history:
            return []
        return [
            {
                "title": "Checks completed",
                "summary": (
                    "During our check, we asked about additional warning signs "
                    f"including {_join_and(asked_history[:6])}."
                ),
            }
        ]

    steps: list[dict[str, str]] = []
    concluded = str(getattr(trace, "concluded_condition", "") or "").strip()
    traversals = sorted(
        trace.condition_traversals or [],
        key=lambda t: (t.rank, -t.risk_score),
    )

    if concluded:
        match = next((t for t in traversals if t.condition == concluded), None)
        if match is None:
            concluded_cf = concluded.casefold()
            match = next(
                (t for t in traversals if t.condition.strip().casefold() == concluded_cf),
                None,
            )

        support = [f for f in (match.supporting_factors if match else []) if f]
        if not support and match is not None:
            support = [
                n.name
                for n in (match.nodes or ())
                if n.label == "Factor"
                and str((n.properties or {}).get("scope") or "concluded").strip().lower()
                == "concluded"
                and str((n.properties or {}).get("polarity") or "").strip().lower()
                == "affirmed"
            ]

        if support:
            steps.append(
                {
                    "title": "What you shared",
                    "summary": (
                        f"From what you shared, these factors support {concluded}: "
                        f"{_join_and(support)}."
                    ),
                }
            )
        else:
            steps.append(
                {
                    "title": "What you shared",
                    "summary": (
                        f"Based on what you shared, your symptoms align most closely "
                        f"with {concluded}."
                    ),
                }
            )

        denied = _extract_denied_factors(match, trace)
        if denied:
            steps.append(
                {
                    "title": "Checks completed",
                    "summary": (
                        f"These screened factors were not present: "
                        f"{_join_and(denied[:6])}."
                    ),
                }
            )
        elif asked_history:
            support_cf = {s.casefold() for s in support}
            extra_asked = [a for a in asked_history if a.casefold() not in support_cf]
            if extra_asked:
                steps.append(
                    {
                        "title": "Checks completed",
                        "summary": (
                            "We also checked for additional warning signs including "
                            f"{_join_and(extra_asked[:6])}."
                        ),
                    }
                )

        has_paths = bool(
            match
            and any(
                s.action in ("traverse_direct", "traverse_mediated", "evidence_link")
                for s in (match.steps or ())
            )
        )
        if match and (support or has_paths):
            rationale = _condition_rationale(match, prefer_v6=True)
            steps.append(
                {
                    "title": f"Why {concluded} is the closest match",
                    "summary": rationale,
                }
            )
        elif not denied:
            steps.append(
                {
                    "title": "Checks completed",
                    "summary": (
                        "No other warning signs on our review pointed to a different "
                        "serious condition."
                    ),
                }
            )

        return steps[:_MAX_STEPS]

    # Legacy / un-concluded multi-condition traces
    factors = [f for f in (trace.matched_factors or []) if f]
    if factors:
        steps.append(
            {
                "title": "What you shared",
                "summary": (
                    "From what you shared, these clinical factors were identified: "
                    f"{_join_and(factors)}."
                ),
            }
        )
    else:
        steps.append(
            {
                "title": "What you shared",
                "summary": (
                    "Your symptoms were reviewed against common low back pain "
                    "warning patterns to guide your next step."
                ),
            }
        )

    traversals = traversals[:_MAX_CONDITIONS]
    inference = (getattr(trace, "inference", "") or "").strip().lower()

    if traversals and inference in {"agentic", "llm", "amie_kg"}:
        names = _join_and([t.condition for t in traversals])
        steps.append(
            {
                "title": "Patterns reviewed",
                "summary": (
                    f"Conditions inspected, in the order they were opened, were {names}."
                ),
            }
        )
        steps.append(
            {
                "title": "How these details fit together",
                "summary": _condition_rationale(traversals[0], prefer_v6=True),
            }
        )
    elif traversals:
        top = traversals[0]
        steps.append(
            {
                "title": f"Why {top.condition} is the closest match",
                "summary": (
                    f"{top.condition} is the closest match to what you described. "
                    f"{_condition_rationale(top, prefer_v6=True)}"
                ),
            }
        )
        others = traversals[1:]
        if others:
            names = _join_and([t.condition for t in others])
            steps.append(
                {
                    "title": "Other patterns considered",
                    "summary": f"Other conditions also considered were {names}.",
                }
            )
    elif trace.candidate_conditions:
        steps.append(
            {
                "title": "Patterns considered",
                "summary": (
                    "Candidate conditions reviewed for your symptoms were "
                    f"{_join_and(list(trace.candidate_conditions)[:_MAX_CONDITIONS])}."
                ),
            }
        )

    return steps[:_MAX_STEPS]


def format_reasoning_steps(
    trace: GraphTraversalTrace | None,
    *,
    llm_steps: list[dict[str, str]] | None = None,
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    final_decide_thought: str = "",
    agent_triage_reason: str = "",
) -> list[str]:
    """Return ordered ``Title: summary`` lines for plain-text exports."""
    structured = build_reasoning_steps(
        trace,
        llm_steps=llm_steps,
        intake_history=intake_history,
        final_decide_thought=final_decide_thought,
        agent_triage_reason=agent_triage_reason,
    )
    return [f"{item['title']}: {item['summary']}" for item in structured]


def reasoning_text(
    trace: GraphTraversalTrace | None,
    *,
    llm_steps: list[dict[str, str]] | None = None,
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    final_decide_thought: str = "",
    agent_triage_reason: str = "",
) -> str:
    """Serialize Arm 2 reasoning steps as clean newline-separated ``Title: summary`` lines."""
    lines = format_reasoning_steps(
        trace,
        llm_steps=llm_steps,
        intake_history=intake_history,
        final_decide_thought=final_decide_thought,
        agent_triage_reason=agent_triage_reason,
    )
    return "\n".join(lines)


def reasoning_steps_from_text(text: str) -> list[ReasoningStepItem]:
    """Restore structured steps from legacy saved ``reasoning_text`` strings."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    out: list[ReasoningStepItem] = []
    for raw_line in cleaned.splitlines():
        line = _NUMBERED_PREFIX.sub("", raw_line.strip()).strip()
        if not line:
            continue
        if ":" in line:
            head, tail = line.split(":", 1)
            title = " ".join(head.split()).strip()
            summary = " ".join(tail.split()).strip()
            if title and summary and len(title) <= 64:
                if _is_dropped_title(title):
                    continue
                out.append(ReasoningStepItem(title=title, summary=summary))
                if len(out) >= _MAX_STEPS:
                    break
                continue
        out.append(ReasoningStepItem(title=f"Step {len(out) + 1}", summary=line))
        if len(out) >= _MAX_STEPS:
            break
    return out
