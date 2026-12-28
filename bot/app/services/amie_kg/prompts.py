"""Prompt builders for AMIE Step 2 (Decide) and Step 3 (Draft, Clarify, Repair).

Loads the live hand-editable clinical reasoning framework from the active
:class:`~app.domains.base.DomainPack` (mtime-cached so edits take effect
immediately) and renders the Knowledge Graph State Board with an explicit
Question Budget Banner on every Step 2 call.

Invariant: Advisory ``bayesian_context`` (posteriors, drivers, and optional
suggested-factor hints) may be rendered ONLY in internal Step 2 prompts when
present; Bayesian posteriors/probabilities are NEVER rendered into Step 3
patient-facing prompts or replies.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from app.config import settings
from app.domains import (
    DomainPack,
    clear_prompt_cache,
    get_domain_pack,
    load_prompt_file,
    pack_from_state,
)
from app.orchestrator.checklist import format_checklist_summary
from app.orchestrator.messages import recent_conversation_turns
from app.services.graphrag.graph_client_protocol import format_path_segment
from app.services.graphrag.local_graph import LocalGraphClient
from app.services.graphrag.ontology import (
    RedFlagOntology,
    render_ontology_card,
)
from app.services.wording_checks import explain_advice_failures

CLINICAL_REASONING_FRAMEWORK_PATH: Path = (
    get_domain_pack().step2_framework_path
    or (
        Path(__file__).resolve().parents[2]
        / "domains"
        / "low_back"
        / "prompts"
        / "clinical_reasoning_framework.md"
    )
)

_WORD_RE = re.compile(r"[a-z0-9]+")

_DEFAULT_STEP2_MODE_GUIDANCE = (
    'DECISION MODE: Clarify the symptom pattern and screen core red-flag domains, '
    "then dig the most likely serious family or families with remaining question "
    'budget before extra mechanical confirmation. Choose decision="advise" once a '
    "safe triage recommendation is grounded after that digging, or when the "
    "question budget is exhausted. Do NOT keep asking just to fill every HPI slot "
    "once the clinical pattern is clear, and avoid re-asking HPI slots the "
    "patient already could not answer."
)


def load_clinical_reasoning_framework(
    path: Path | None = None,
    *,
    pack: DomainPack | None = None,
) -> str:
    """Load the live clinical reasoning framework markdown, stripping leading HTML comments.

    Cached by ``(mtime_ns, size)`` so editing the framework file immediately
    changes live reasoning without restarting the process.
    """
    if path is not None:
        target = path
    elif pack is not None and pack.step2_framework_path is not None:
        target = pack.step2_framework_path
    else:
        target = CLINICAL_REASONING_FRAMEWORK_PATH
    return load_prompt_file(target)


def clear_framework_cache() -> None:
    """Clear the mtime cache for domain prompt files (useful in tests)."""
    clear_prompt_cache()


def _format_banned_abbreviations_clause(
    pack: DomainPack,
    *,
    with_glosses: bool = False,
) -> str:
    abbrevs = [*pack.banned_abbreviations.keys(), "ER", "ED"]
    seen: list[str] = []
    for tok in abbrevs:
        cleaned = str(tok).strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    if len(seen) > 1:
        abbrev_list = ", ".join(seen[:-1]) + f", or {seen[-1]}"
    elif seen:
        abbrev_list = seen[0]
    else:
        abbrev_list = "ER or ED"

    if not with_glosses:
        return abbrev_list

    gloss_items = ["'emergency department'"]
    for gloss in pack.banned_abbreviations.values():
        g = str(gloss or "").strip()
        if g:
            gloss_items.append(f"'{g}'")
    if len(gloss_items) > 1:
        examples = ", ".join(gloss_items[:-1]) + f", or {gloss_items[-1]}"
    else:
        examples = gloss_items[0]
    return f"{abbrev_list} (for example say {examples})"


def render_question_budget_banner(kg_board: Mapping[str, Any]) -> str:
    """Render the explicit Question Budget Banner required at the top of Step 2."""
    budget = kg_board.get("budget") if isinstance(kg_board.get("budget"), Mapping) else {}
    questions_asked = int(budget.get("questions_asked") or 0)
    max_questions = int(budget.get("max_questions") or 0)
    questions_remaining = int(
        budget.get("questions_remaining")
        if budget.get("questions_remaining") is not None
        else max(0, max_questions - questions_asked)
    )
    consultation_phase = str(kg_board.get("consultation_phase") or "intake")
    return (
        f"QUESTION BUDGET: {questions_asked} asked of {max_questions} max "
        f"({questions_remaining} remaining).\n"
        f"Consult phase: {consultation_phase}.\n"
        "Pace your interview: clarify symptom pattern and screen core red flags, then "
        "dig the most likely serious family or families with remaining budget before "
        "extra mechanical confirmation. Advise once a safe disposition is grounded "
        "after that digging—do not treat this as an exhaustive checklist."
    )


def _recent_conversation_lines(
    state: Mapping[str, Any],
    *,
    max_turns: int = 4,
) -> list[str]:
    turns = recent_conversation_turns(
        state,
        max_turns=max_turns,
        include_fallback_message=True,
    )
    return [
        f"  {'patient' if t['role'] == 'user' else 'clinician'}: {t['content']}"
        for t in turns
    ]


def _format_working_ddx(working_ddx: Sequence[Mapping[str, Any]] | None) -> str:
    """Format working_ddx paths and factor convergence. Never emits posterior floats."""
    if not working_ddx:
        return "  (no conditions triggered yet)"
    lines: list[str] = []
    for row in working_ddx:
        if not isinstance(row, Mapping):
            continue
        cond = str(row.get("condition") or "").strip()
        if not cond:
            continue
        tc_tag = " [TIME-CRITICAL]" if row.get("is_time_critical") else ""
        scoring = [str(f) for f in (row.get("scoring_factors") or ()) if str(f).strip()]
        specific = [str(f) for f in (row.get("specific_factors") or ()) if str(f).strip()]
        paths = [str(p) for p in (row.get("paths") or ()) if str(p).strip()]
        header = f"  - {cond}{tc_tag}"
        if scoring:
            header += f" | scoring_factors: {', '.join(scoring)}"
        if specific:
            header += f" | specific_factors: {', '.join(specific)}"
        lines.append(header)
        for p in paths[:8]:
            lines.append(f"      path: {p}")
    return "\n".join(lines) if lines else "  (no conditions triggered yet)"


def _format_opened_conditions(
    opened_conditions: Sequence[Mapping[str, Any]] | None,
) -> str:
    if not opened_conditions:
        return "  (none yet)"
    lines: list[str] = []
    for row in opened_conditions:
        if not isinstance(row, Mapping):
            continue
        cond = str(row.get("condition") or "").strip()
        if not cond:
            continue
        tc_tag = " [TIME-CRITICAL]" if row.get("is_time_critical") else ""
        via = [str(v).strip() for v in (row.get("opened_via") or ()) if str(v).strip()]
        confirmed_n = int(row.get("confirmed_count") or 0)
        denied_n = int(row.get("denied_count") or 0)
        entry = f"  - {cond}{tc_tag}"
        if via:
            entry += f" | opened_via: {', '.join(via)}"
        entry += f" | confirmed: {confirmed_n}, denied: {denied_n}"
        lines.append(entry)
    return "\n".join(lines) if lines else "  (none yet)"


def _format_unopened_conditions(
    unopened_conditions: Sequence[Mapping[str, Any]] | None,
) -> str:
    if not unopened_conditions:
        return "  (none remaining)"
    lines: list[str] = []
    for row in unopened_conditions:
        if not isinstance(row, Mapping):
            continue
        cond = str(row.get("condition") or "").strip()
        if not cond:
            continue
        tc_tag = " [TIME-CRITICAL]" if row.get("is_time_critical") else ""
        denied_n = int(row.get("denied_count") or 0)
        lines.append(f"  - {cond}{tc_tag} | denied: {denied_n}")
    return "\n".join(lines) if lines else "  (none remaining)"


def _format_driver_entries(rows: Sequence[Any], *, max_drivers: int = 5) -> str:
    parts: list[str] = []
    for drv in list(rows)[:max_drivers]:
        if isinstance(drv, Mapping):
            fac = str(drv.get("factor") or "").strip()
            st = str(drv.get("state") or "").strip()
            delta = drv.get("delta")
            direction = str(drv.get("direction") or "").strip()
        else:
            fac = str(getattr(drv, "factor", "") or "").strip()
            st = str(getattr(drv, "state", "") or "").strip()
            delta = getattr(drv, "delta", None)
            direction = str(getattr(drv, "direction", "") or "").strip()
        if not fac:
            continue
        item = f"{fac}={st}" if st else fac
        if delta is not None:
            try:
                item += f" ({float(delta):+.3f})"
            except (TypeError, ValueError):
                pass
        elif direction:
            item += f" ({direction})"
        parts.append(item)
    return ", ".join(parts)


def _format_bayesian_context(bayesian_context: Any) -> str:
    """Format advisory ``bayesian_context`` for internal Step 2 reasoning only.

    Returns ``""`` when ``bayesian_context`` is ``None`` or empty so default
    ``llm`` mode emits zero extra prompt characters.
    """
    if not isinstance(bayesian_context, Mapping) or not bayesian_context:
        return ""

    raw_posteriors = bayesian_context.get("posteriors")
    posteriors: list[tuple[str, float]] = []
    if isinstance(raw_posteriors, Mapping):
        for cond, prob in raw_posteriors.items():
            name = str(cond or "").strip()
            if not name:
                continue
            try:
                posteriors.append((name, float(prob)))
            except (TypeError, ValueError):
                continue
        posteriors.sort(key=lambda item: (-item[1], item[0]))

    raw_drivers = bayesian_context.get("drivers")
    drivers_by_cond: dict[str, list[Any]] = {}
    if isinstance(raw_drivers, Mapping):
        for cond, rows in raw_drivers.items():
            name = str(cond or "").strip()
            if name and isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                entries = list(rows)
                if entries:
                    drivers_by_cond[name] = entries

    raw_suggested = bayesian_context.get("suggested_factors")
    suggested: list[str] = []
    if isinstance(raw_suggested, Sequence) and not isinstance(raw_suggested, (str, bytes)):
        for fac in raw_suggested:
            text = str(fac or "").strip()
            if text and text not in suggested:
                suggested.append(text)

    if not posteriors and not drivers_by_cond and not suggested:
        return ""

    lines = [
        "BAYESIAN CONTEXT (advisory — internal Step 2 reasoning only; "
        "NEVER mention numbers/probabilities to the patient):"
    ]
    model_version = str(bayesian_context.get("model_version") or "").strip()
    if model_version:
        lines.append(f"- Model: {model_version}")

    seen_conds: set[str] = set()
    if posteriors:
        lines.append("- Condition posteriors (advisory):")
        for cond, prob in posteriors:
            seen_conds.add(cond)
            lines.append(f"  - {cond}: {prob:.3f}")
            cond_drivers = drivers_by_cond.get(cond)
            if cond_drivers:
                formatted = _format_driver_entries(cond_drivers)
                if formatted:
                    lines.append(f"      drivers: {formatted}")

    extra_drivers = [
        (cond, rows) for cond, rows in drivers_by_cond.items() if cond not in seen_conds
    ]
    if extra_drivers:
        lines.append("- Moving-answer drivers:")
        for cond, rows in extra_drivers:
            formatted = _format_driver_entries(rows)
            if formatted:
                lines.append(f"  - {cond}: {formatted}")

    if suggested:
        lines.append(
            "- Optional suggested factors (hint only — you choose the next question): "
            f"{', '.join(suggested[:6])}"
        )

    return "\n".join(lines)


def format_kg_board_for_prompt(kg_board: Mapping[str, Any]) -> str:
    """Render the KG State Board for Step 2 (with optional advisory Bayesian context)."""
    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ()) if str(f).strip()]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ()) if str(f).strip()]
    unknown = [str(f) for f in (kg_board.get("unknown_factors") or ()) if str(f).strip()]
    open_slots = [str(s) for s in (kg_board.get("open_hpi_slots") or ()) if str(s).strip()]

    ddx_block = _format_working_ddx(kg_board.get("working_ddx"))
    opened_block = _format_opened_conditions(kg_board.get("opened_conditions"))
    unopened_block = _format_unopened_conditions(kg_board.get("unopened_conditions"))

    base = (
        "KG STATE BOARD:\n"
        f"- Confirmed factors: {', '.join(confirmed) if confirmed else '(none)'}\n"
        f"- Denied factors: {', '.join(denied) if denied else '(none)'}\n"
        f"- Unknown factors (asked, patient unsure): {', '.join(unknown) if unknown else '(none)'}\n"
        f"- Open HPI slots: {', '.join(open_slots) if open_slots else '(none)'}\n"
        f"- Working DDx (grounded KG paths):\n{ddx_block}\n"
        f"- Opened condition neighborhoods:\n{opened_block}\n"
        f"- Unopened condition neighborhoods:\n{unopened_block}"
    )
    bayes_block = _format_bayesian_context(kg_board.get("bayesian_context"))
    if bayes_block:
        return f"{base}\n\n{bayes_block}"
    return base


def _render_framework_body(
    framework_template: str,
    *,
    ontology: RedFlagOntology,
    pack: DomainPack | None = None,
    sort_mode: str = "heuristic",
) -> str:
    """Substitute ``{ontology_card}`` in the clinical reasoning framework."""
    if "{ontology_card}" in framework_template:
        return framework_template.replace(
            "{ontology_card}",
            render_ontology_card(ontology, pack=pack, sort_mode=sort_mode),
        )
    return framework_template


def acuity_wording_rules(triage_level: str) -> str:
    """Return exact patient-wording obligations matching ``wording_checks.py``."""
    level = (triage_level or "").strip()
    if level == "emergency_care":
        return (
            "Acuity wording (MANDATORY for emergency_care): direct the patient to go to "
            "the emergency department or call emergency services, and explicitly include "
            "the word 'now', 'immediately', or 'right away'. Do NOT recommend urgent care, "
            "routine care, or self-care."
        )
    if level == "urgent_care":
        return (
            "Acuity wording (MANDATORY for urgent_care): in the main recommendation, "
            "explicitly say 'urgent care', 'urgent care clinic', or 'same-day appointment' "
            "AND explicitly say 'today' or 'same day' (writing only 'urgent in-person care' "
            "is NOT sufficient). Do NOT make routine care or self-care the main "
            "recommendation. Mention the emergency department ONLY in a later conditional "
            "safety-net sentence introduced by 'If', 'Unless', or 'Should you develop'."
        )
    return (
        "Acuity wording (MANDATORY for routine_care): in the main recommendation, "
        "explicitly include the words 'routine care', followed by a conditional "
        "'If ...' safety-net sentence describing warning signs that should prompt "
        "urgent or emergency evaluation. Do NOT recommend urgent care or the emergency "
        "department outside a conditional 'If ...' safety-net sentence."
    )


def build_decide_messages(
    state: Mapping[str, Any],
    *,
    kg_board: Mapping[str, Any],
    ontology: RedFlagOntology,
    pack: DomainPack | None = None,
    force_advise: bool = False,
    max_history_turns: int = 4,
    framework_path: Path | None = None,
) -> list[dict[str, str]]:
    """Build the AMIE Step 2 (Decide) prompt messages."""
    active_pack = pack if pack is not None else pack_from_state(state)
    budget_banner = render_question_budget_banner(kg_board)
    checklist_summary = format_checklist_summary(
        state.get("clinical_checklist"),
        max_items=24,
    )
    framework_raw = load_clinical_reasoning_framework(
        framework_path,
        pack=active_pack,
    )
    sort_mode = str(kg_board.get("sort_mode") or settings.kg_board_sort)
    framework_body = _render_framework_body(
        framework_raw,
        ontology=ontology,
        pack=active_pack,
        sort_mode=sort_mode,
    )
    board_block = format_kg_board_for_prompt(kg_board)

    bundling_allowed = bool(kg_board.get("bundling_allowed", True))
    if bundling_allowed:
        bundling_guidance = (
            'BUNDLING POLICY: Bundling is ENABLED. When decision="ask", select 1 to 3 '
            "total items combined across target_factors (unasked askable canonical "
            "factors from the Grounded ontology card) and target_slots (from Open HPI "
            "slots). You may ask from any opened neighborhood, open one or more "
            "unopened neighborhoods, and combine factors across multiple opened "
            "neighborhoods if the question budget allows."
        )
    else:
        bundling_guidance = (
            'BUNDLING POLICY: Bundling is DISABLED. When decision="ask", select AT MOST '
            "1 total item (either 1 unasked askable KG factor from the Grounded "
            "ontology card OR 1 open HPI slot)."
        )

    budget = kg_board.get("budget") if isinstance(kg_board.get("budget"), Mapping) else {}
    questions_remaining = int(budget.get("questions_remaining") or 0)
    if questions_remaining <= 0:
        mode_guidance = (
            "FORCE ADVISE MODE (QUESTION BUDGET EXHAUSTED): You MUST choose "
            'decision="advise". Do NOT choose "ask". Select the single most clinically '
            "appropriate concluded_condition from the valid ontology conditions and choose "
            "triage_level (routine_care, urgent_care, or emergency_care) grounded strictly "
            "in the KG STATE BOARD, RECORDED HPI CHECKLIST, and RECENT CONVERSATION. Do not default to "
            "Non-specific Mechanical Cause solely because specific_factors is empty or "
            "those specific factors were denied. If several findings, including weak or "
            "background factors, point to the same serious condition, conclude that "
            "condition rather than Non-specific Mechanical Cause. Later denied or unknown "
            "discriminators do not cancel a serious cluster whose original affirmed "
            "converging factors are still present."
        )
    elif force_advise:
        mode_guidance = (
            "FORCE ADVISE MODE (CLOSING PROMPT CONFIRMED): The patient has confirmed they "
            "have no additional symptoms to share. You MUST choose "
            'decision="advise". Do NOT choose "ask". Select the single most clinically '
            "appropriate concluded_condition from the valid ontology conditions and choose "
            "triage_level (routine_care, urgent_care, or emergency_care) grounded strictly "
            "in the KG STATE BOARD, RECORDED HPI CHECKLIST, and RECENT CONVERSATION. "
            "If several findings, including weak or background factors, point to the "
            "same serious condition, conclude that condition rather than "
            "Non-specific Mechanical Cause. Later denied or unknown discriminators do "
            "not cancel a serious cluster whose original affirmed converging factors "
            "are still present."
        )
    else:
        mode_guidance = active_pack.load_step2_guidance() or _DEFAULT_STEP2_MODE_GUIDANCE

    convo_lines = _recent_conversation_lines(state, max_turns=max_history_turns)
    convo_block = "\n".join(convo_lines) if convo_lines else "  (no prior turns)"

    ordered_valid_conditions = (
        sorted(ontology.conditions, key=str.casefold)
        if sort_mode.strip().lower() == "alphabetical"
        else ontology.conditions
    )
    valid_conditions = ", ".join(ordered_valid_conditions)
    decide_contract = (
        "STEP 2 OUTPUT CONTRACT:\n"
        "Return ONLY one valid JSON object matching this exact schema (no prose outside JSON):\n"
        "{\n"
        '  "thought": "concise clinical reasoning in 1-3 short sentences (state why you are opening or screening target_conditions, or why you are advising)",\n'
        '  "decision": "ask" | "advise",\n'
        '  "target_conditions": ["<canonical ontology condition neighborhood(s) opened or screened on this ask turn>"],\n'
        '  "target_factors": ["<unasked askable canonical factor from the Grounded ontology card>"],\n'
        '  "target_slots": ["<slot from open_hpi_slots>"],\n'
        '  "concluded_condition": "<exact condition from ontology when advising, else empty string>",\n'
        '  "triage_level": "routine_care" | "urgent_care" | "emergency_care" | "none",\n'
        '  "cited_factors": ["<canonical confirmed or denied KG factors supporting this decision>"],\n'
        '  "rationale": "concise clinical justification tied to KG paths in 1-3 short sentences"\n'
        "}\n"
        f"Valid condition values (target_conditions / concluded_condition): {valid_conditions}.\n"
        'When decision="ask": set concluded_condition="" and triage_level="none", populate '
        "target_conditions with the ontology condition neighborhood(s) you are opening or "
        "screening (one or multiple if budget/bundling allows), and populate target_factors "
        "(unasked askable canonical factors from the Grounded ontology card) and/or "
        "target_slots (from Open HPI slots).\n"
        'When decision="advise": set target_conditions=[], target_factors=[], and '
        "target_slots=[], set concluded_condition to one exact valid condition, and set "
        'triage_level to "routine_care", "urgent_care", or "emergency_care".'
    )

    system_content = (
        f"{framework_body}\n\n"
        f"{decide_contract}\n"
    )
    user_content = (
        f"{budget_banner}\n\n"
        f"RECORDED HPI CHECKLIST:\n{checklist_summary}\n\n"
        f"{board_block}\n\n"
        f"{bundling_guidance}\n"
        f"{mode_guidance}\n\n"
        f"RECENT CONVERSATION:\n{convo_block}\n"
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _content_tokens(
    text: str,
    *,
    stopwords: frozenset[str] | None = None,
) -> set[str]:
    effective = (
        stopwords
        if stopwords is not None
        else get_domain_pack().clarification_stopwords
    )
    return {
        tok
        for tok in _WORD_RE.findall((text or "").casefold())
        if len(tok) > 3 and tok not in effective
    }


def _match_clarification_factors(
    patient_question: str,
    *,
    ontology: RedFlagOntology,
    stopwords: frozenset[str] | None = None,
    asked_factors: Sequence[str] = (),
    target_factors: Sequence[str] = (),
    max_factors: int = 4,
) -> list[str]:
    q_text = (patient_question or "").strip()
    if not q_text:
        return []
    q_cf = q_text.casefold()
    q_tokens = _content_tokens(q_text, stopwords=stopwords)

    scored: list[tuple[int, str]] = []
    for factor in ontology.all_factors:
        spec = ontology.get_factor_question_spec(factor)
        score = 0
        if factor.casefold() in q_cf:
            score += 10
        if spec is not None:
            for syn in spec.synonyms:
                s = syn.strip().casefold()
                if s and len(s) >= 3 and s in q_cf:
                    score += 8
            if q_tokens:
                intent_tokens = _content_tokens(
                    " ".join([factor, spec.intent, spec.fallback, *spec.synonyms]),
                    stopwords=stopwords,
                )
                overlap = len(q_tokens & intent_tokens)
                score += overlap * 2
        elif q_tokens:
            overlap = len(q_tokens & _content_tokens(factor, stopwords=stopwords))
            score += overlap * 2
        if score > 0:
            scored.append((score, factor))

    scored.sort(key=lambda item: (-item[0], item[1]))
    matched = [fac for _, fac in scored[:max_factors]]
    if matched:
        return matched

    # Generic clarifying question ("what do you mean by that?" / "why ask that?"):
    # ground strictly in the previously asked factor(s) or current target factor(s).
    fallback: list[str] = []
    canonical_by_cf = {f.casefold(): f for f in ontology.all_factors}
    for raw in (*asked_factors, *target_factors):
        canon = canonical_by_cf.get(str(raw or "").strip().casefold())
        if canon and canon not in fallback:
            fallback.append(canon)
        if len(fallback) >= max_factors:
            break
    return fallback


def build_kg_clarification_packet(
    patient_question: str,
    *,
    ontology: RedFlagOntology,
    pack: DomainPack | None = None,
    graph_client: LocalGraphClient | None = None,
    asked_factors: Sequence[str] = (),
    target_factors: Sequence[str] = (),
    max_factors: int = 4,
) -> str:
    """Build a compact KG Clarification Packet for a mid-intake patient question."""
    q_text = (patient_question or "").strip()
    if not q_text:
        return ""

    active_pack = pack if pack is not None else get_domain_pack()
    factors = _match_clarification_factors(
        q_text,
        ontology=ontology,
        stopwords=active_pack.clarification_stopwords,
        asked_factors=asked_factors,
        target_factors=target_factors,
        max_factors=max_factors,
    )
    if not factors:
        return (
            "KG CLARIFICATION PACKET:\n"
            f"- Patient question: {q_text}\n"
            "- Matching KG factor entries: (none — briefly explain that you cannot "
            "answer beyond the screening questions and proceed with the next question)."
        )

    paths_by_factor: dict[str, list[str]] = {}
    if graph_client is not None:
        try:
            for seg in graph_client.paths_for_factors(factors):
                line = format_path_segment(seg, include_specific=True)
                bucket = paths_by_factor.setdefault(seg.factor, [])
                if line and line not in bucket and len(bucket) < 3:
                    bucket.append(line)
        except Exception:  # noqa: BLE001 — packet still has spec intent/fallback
            pass

    banned_clause = _format_banned_abbreviations_clause(active_pack)
    lines = [
        "KG CLARIFICATION PACKET (use ONLY these grounded entries to answer the "
        "patient's question in 1-2 plain-language sentences; do NOT give a diagnosis "
        f"or triage recommendation, and never output {banned_clause}, "
        "'knowledge graph', or 'ontology'):",
        f"- Patient question: {q_text}",
    ]
    for fac in factors:
        spec = ontology.get_factor_question_spec(fac)
        intent = spec.intent.strip() if spec and spec.intent else ""
        fallback = spec.fallback.strip() if spec and spec.fallback else ""
        lines.append(f"- Factor: {fac}")
        if intent:
            lines.append(f"    meaning/intent: {intent}")
        if fallback:
            lines.append(f"    plain-language phrasing: {fallback}")
        for path in paths_by_factor.get(fac, ()):
            lines.append(f"    kg_link: {path}")
    return "\n".join(lines)


def build_draft_ask_messages(
    state: Mapping[str, Any],
    *,
    kg_board: Mapping[str, Any],
    target_factors: Sequence[str],
    target_slots: Sequence[str],
    ontology: RedFlagOntology,
    pack: DomainPack | None = None,
    patient_question: str = "",
    clarification_packet: str | None = None,
    graph_client: LocalGraphClient | None = None,
    max_history_turns: int = 4,
) -> list[dict[str, str]]:
    """Build the AMIE Step 3 prompt for drafting an intake ``ask`` turn."""
    active_pack = pack if pack is not None else pack_from_state(state)
    convo_lines = _recent_conversation_lines(state, max_turns=max_history_turns)
    convo_block = "\n".join(convo_lines) if convo_lines else "  (first turn)"
    checklist_summary = format_checklist_summary(
        state.get("clinical_checklist"),
        max_items=24,
    )
    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ()) if str(f).strip()]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ()) if str(f).strip()]

    target_lines: list[str] = []
    for fac in target_factors:
        spec = ontology.get_factor_question_spec(fac)
        intent = spec.intent.strip() if spec and spec.intent else ""
        line = f"  - KG factor: {fac}"
        if intent:
            line += f" | intent: {intent}"
        target_lines.append(line)

    for slot in target_slots:
        slot_spec = active_pack.hpi_slot_spec(slot)
        if slot_spec is not None and slot_spec.intake_brief:
            target_lines.append(f"  - HPI slot: {slot} | ask about: {slot_spec.intake_brief}")
        else:
            target_lines.append(f"  - HPI slot: {slot}")

    targets_block = "\n".join(target_lines) if target_lines else "  (none)"

    clarification_block = ""
    if clarification_packet is not None:
        packet = clarification_packet
    elif (patient_question or "").strip():
        prior_asked = [
            str(f)
            for f in (state.get("asked_factors") or ())
            if isinstance(f, str) and f.strip()
        ]
        packet = build_kg_clarification_packet(
            patient_question,
            ontology=ontology,
            pack=active_pack,
            graph_client=graph_client,
            asked_factors=prior_asked,
            target_factors=target_factors,
        )
    else:
        packet = ""

    if packet:
        clarification_block = (
            f"\n{packet}\n"
            "CLARIFICATION INSTRUCTION: First answer the patient's question briefly "
            "in 1-2 plain-language sentences strictly from the KG Clarification Packet "
            "above (do NOT give a disposition or diagnosis). Then ask the next "
            "screening question for the targets below.\n"
        )

    banned_clause = _format_banned_abbreviations_clause(active_pack)
    content = (
        "Task: Draft the next plain-language patient question (AMIE Step 3 - ask).\n"
        "Return ONLY one valid JSON object matching this exact schema (no prose outside JSON):\n"
        "{\n"
        '  "patient_response": "<concise, natural patient-facing question>",\n'
        '  "named_factors": ["<canonical KG factors referenced, if any>"],\n'
        '  "named_conditions": []\n'
        "}\n\n"
        "Strict rules:\n"
        "- Ask ONLY about the target KG factor(s) and/or HPI slot(s) listed below.\n"
        "- Write 1-2 short, natural conversational sentences that weave the listed target(s) "
        "together smoothly—do NOT use bullet lists, questionnaire formatting, or a "
        "\"say 'none'\" footer.\n"
        "- Check your prior clinician turns in RECENT CONVERSATION and vary your phrasing: "
        "do NOT reuse the same opening phrase or stock wrapper (such as 'To help me "
        "understand...' or 'could you let me know if any of the following apply') multiple "
        "turns in a row.\n"
        "- Briefly build on what the patient just shared when natural, then ask directly "
        "in everyday language.\n"
        "- Do NOT give a triage disposition or recommend emergency department, urgent care, "
        "routine care, or self-care on an ask turn.\n"
        "- Do NOT diagnose or prescribe.\n"
        f"- NEVER use abbreviations {banned_clause}, and NEVER mention "
        "'knowledge graph' or 'ontology'.\n"
        "- Never state any denied or unconfirmed factor as present.\n"
        f"{clarification_block}\n"
        f"TARGETS TO ASK:\n{targets_block}\n\n"
        f"KNOWN CHART CONTEXT (do not re-ask known facts):\n"
        f"  Confirmed factors: {', '.join(confirmed) if confirmed else '(none)'}\n"
        f"  Denied factors: {', '.join(denied) if denied else '(none)'}\n"
        f"  Recorded checklist:\n{checklist_summary}\n\n"
        f"RECENT CONVERSATION:\n{convo_block}\n"
    )
    return [{"role": "user", "content": content}]


def _format_chunk_matches_block(
    chunk_matches: Sequence[Mapping[str, Any] | Any] | None,
    *,
    max_chunks: int = 8,
) -> str:
    if not chunk_matches:
        return ""
    lines = [
        "RETRIEVED CLINICAL EVIDENCE CHUNKS (optional grounding; cite ONLY exact chunk_ids "
        "from this list in cited_chunk_ids):"
    ]
    for item in list(chunk_matches)[:max_chunks]:
        if isinstance(item, Mapping):
            cid = str(item.get("chunk_id") or "").strip()
            src = str(item.get("source") or cid).strip()
            snippet = " ".join(str(item.get("snippet") or "").split())[:360]
        else:
            cid = str(getattr(item, "chunk_id", "") or "").strip()
            src = str(getattr(item, "source", "") or cid).strip()
            snippet = " ".join(str(getattr(item, "snippet", "") or "").split())[:360]
        if not cid:
            continue
        lines.append(f"  - [{cid}] ({src}): {snippet}")
    return ("\n".join(lines) + "\n\n") if len(lines) > 1 else ""


def build_draft_advise_messages(
    state: Mapping[str, Any],
    *,
    kg_board: Mapping[str, Any],
    concluded_condition: str,
    triage_level: str,
    cited_factors: Sequence[str],
    rationale: str,
    pack: DomainPack | None = None,
    chunk_matches: Sequence[Mapping[str, Any] | Any] = (),
    max_history_turns: int = 4,
) -> list[dict[str, str]]:
    """Build the AMIE Step 3 prompt for drafting a grounded ``advise`` disposition.

    Invariant: NEVER renders Bayesian posterior floats or percentages.
    """
    active_pack = pack if pack is not None else pack_from_state(state)
    convo_lines = _recent_conversation_lines(state, max_turns=max_history_turns)
    convo_block = "\n".join(convo_lines) if convo_lines else "  (no prior turns)"
    checklist_summary = format_checklist_summary(
        state.get("clinical_checklist"),
        max_items=24,
    )
    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ()) if str(f).strip()]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ()) if str(f).strip()]
    ddx_block = _format_working_ddx(kg_board.get("working_ddx"))
    chunks_block = _format_chunk_matches_block(chunk_matches)
    acuity_rules = acuity_wording_rules(triage_level)
    banned_clause = _format_banned_abbreviations_clause(active_pack, with_glosses=True)

    content = (
        "Task: Draft the plain-language triage recommendation for the patient "
        "(AMIE Step 3 - advise).\n"
        "Return ONLY one valid JSON object matching this exact schema (no prose outside JSON):\n"
        "{\n"
        '  "patient_response": "<clear, empathic triage recommendation>",\n'
        '  "named_factors": ["<canonical KG factors referenced>"],\n'
        '  "named_conditions": ["<canonical condition referenced, at most the concluded_condition>"],\n'
        '  "cited_chunk_ids": ["<exact chunk_id from retrieved chunks, if any>"]\n'
        "}\n\n"
        "GROUNDED CLINICAL DECISION (follow strictly):\n"
        f"- Concluded condition: {concluded_condition}\n"
        f"- Triage level: {triage_level}\n"
        f"- Cited KG factors: {', '.join(cited_factors) if cited_factors else '(none)'}\n"
        f"- Clinical rationale: {rationale or '(grounded in KG evidence below)'}\n\n"
        f"{acuity_rules}\n\n"
        "Strict wording & provenance rules:\n"
        "- State the recommended triage action clearly and early in everyday language "
        "(do NOT print internal snake_case level names like routine_care, urgent_care, "
        "or emergency_care).\n"
        "- Explain the reasoning briefly in terms of the confirmed interacting factors.\n"
        f"- NEVER use abbreviations {banned_clause}.\n"
        "- NEVER say 'knowledge graph' or 'ontology'.\n"
        "- NEVER state probabilities, percentages, posteriors, or likelihood numbers.\n"
        "- NEVER diagnose and NEVER prescribe medications or treatments.\n"
        "- Do NOT name any clinical condition other than the concluded condition above, "
        "and do NOT state any denied or unconfirmed factor as present.\n"
        "- Keep patient_response concise (under 1000 characters).\n\n"
        "GROUNDED KG EVIDENCE:\n"
        f"- Confirmed factors: {', '.join(confirmed) if confirmed else '(none)'}\n"
        f"- Denied factors: {', '.join(denied) if denied else '(none)'}\n"
        f"- Working DDx KG paths:\n{ddx_block}\n"
        f"- Recorded checklist:\n{checklist_summary}\n\n"
        f"{chunks_block}"
        f"RECENT CONVERSATION:\n{convo_block}\n"
    )
    return [{"role": "user", "content": content}]


def _explain_step3_failures(
    failures: Sequence[str],
    *,
    valid_chunk_ids: Sequence[str] = (),
    pack: DomainPack | None = None,
) -> str:
    extra_lines: list[str] = []
    standard: list[str] = []
    for item in failures:
        if item == "ask_recommends_care":
            extra_lines.append(
                "- Do NOT recommend emergency department, urgent care, routine care, "
                "or self-care on an intake question turn."
            )
        elif item == "missing_patient_response":
            extra_lines.append("- Provide a non-empty patient_response string inside the JSON.")
        elif item.startswith("invalid_chunk_id:"):
            bad = item.split(":", 1)[1]
            allowed = ", ".join(valid_chunk_ids) if valid_chunk_ids else "(none available)"
            extra_lines.append(
                f"- Remove ungrounded chunk_id {bad!r} from cited_chunk_ids "
                f"(allowed chunk_ids: {allowed})."
            )
        else:
            standard.append(item)

    parts: list[str] = []
    if standard:
        explained = explain_advice_failures(standard, pack=pack)
        if explained.strip():
            parts.append(explained)
    parts.extend(extra_lines)
    return "\n".join(parts) if parts else "\n".join(f"- {f}" for f in failures)


def build_repair_messages(
    prior_messages: Sequence[Mapping[str, str]],
    *,
    previous_raw: str,
    failures: Sequence[str],
    mode: Literal["ask", "advise"],
    triage_level: str = "",
    valid_chunk_ids: Sequence[str] = (),
    pack: DomainPack | None = None,
) -> list[dict[str, str]]:
    """Append a targeted repair turn feeding exact wording/provenance failures back to Step 3."""
    explained = _explain_step3_failures(
        failures,
        valid_chunk_ids=valid_chunk_ids,
        pack=pack,
    )
    if mode == "advise":
        contract = (
            'Return ONLY valid JSON: {"patient_response": "...", '
            '"named_factors": [], "named_conditions": [], "cited_chunk_ids": []}.'
        )
        acuity_block = f"\n{acuity_wording_rules(triage_level)}" if triage_level else ""
    else:
        contract = (
            'Return ONLY valid JSON: {"patient_response": "...", '
            '"named_factors": [], "named_conditions": []}.'
        )
        acuity_block = ""

    repair_prompt = (
        "Your previous JSON reply failed deterministic clinical wording/provenance checks. "
        "Rewrite the JSON reply to fix EVERY issue below:\n"
        f"{explained}{acuity_block}\n"
        f"{contract}"
    )
    out = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in prior_messages
    ]
    out.append({"role": "assistant", "content": previous_raw or "(empty)"})
    out.append({"role": "user", "content": repair_prompt})
    return out


__all__ = [
    "CLINICAL_REASONING_FRAMEWORK_PATH",
    "acuity_wording_rules",
    "build_decide_messages",
    "build_draft_advise_messages",
    "build_draft_ask_messages",
    "build_kg_clarification_packet",
    "build_repair_messages",
    "clear_framework_cache",
    "format_kg_board_for_prompt",
    "load_clinical_reasoning_framework",
    "render_question_budget_banner",
]
