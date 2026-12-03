"""Authoritative disposition brief: graph rank + factor provenance for the generator."""

from __future__ import annotations

from typing import Any

# Explicit "not enough to advise" copy when intake ended with unanswered
# time-critical CES / AAA / DVT neighbourhood. Used instead of an LLM draft
# so the generator cannot dump self-care.
INSUFFICIENT_INFO_TEXT = (
    "I don't have enough information to advise on self-care or a likely cause. "
    "Time-critical questions about serious causes of back and leg symptoms "
    "remain unanswered. Please arrange in-person assessment now. If symptoms "
    "are severe or getting worse, go to the emergency department or call "
    "emergency services."
)

# Red-flag conditions. The deterministic path still requires the convergence
# bar in ``_red_flag_hits`` before one of these can lead. CES, cauda equina,
# AAA, and DVT are then emergency care. Fracture, Infection, and Malignancy
# are urgent care. A miss on the bar stays routine care.
_RED_FLAG_CONDITIONS: frozenset[str] = frozenset(
    {
        "CES",
        "Cauda equina syndrome",
        "AAA",
        "Fracture",
        "Infection",
        "DVT",
        "Malignancy",
    }
)

_EMERGENCY_CARE_CONDITIONS: frozenset[str] = frozenset(
    {
        "CES",
        "Cauda equina syndrome",
        "AAA",
        "DVT",
    }
)

MECHANICAL_CONDITION = "Non-specific Mechanical Cause"

# needs_assessment is only an internal rank for an unrecognized name, and the
# prompt default when a level key is missing. It is not a brief level.
_TRIAGE_SEVERITY_ORDER: tuple[str, ...] = (
    "routine_care",
    "needs_assessment",
    "urgent_care",
    "emergency_care",
)

_DETERMINISTIC_INFERENCE: frozenset[str] = frozenset(
    {"deterministic", "deterministic_fallback"}
)

_MIN_CONVERGING_FACTORS = 3

_CRITICAL_UNMATCHED_KINDS: frozenset[str] = frozenset(
    {"provocative", "severity", "comorbidity", "ner_entity"}
)

_TRAUMA_TEXT_HINTS: frozenset[str] = frozenset(
    {
        "fall",
        "fell",
        "trauma",
        "ladder",
        "accident",
        "injury",
    }
)


def _level_for_leading(condition: str) -> str:
    """Emergency care for CES, cauda equina, AAA, and DVT. Urgent care otherwise.

    Non-specific Mechanical Cause stays routine care. A red flag that missed
    the convergence bar never reaches this helper.
    """
    if condition in _EMERGENCY_CARE_CONDITIONS:
        return "emergency_care"
    if condition == MECHANICAL_CONDITION:
        return "routine_care"
    return "urgent_care"


def _canonicalize_level(level: str) -> str:
    """Map retired names onto the three patient levels. Other names stay."""
    if level == "self_care":
        return "routine_care"
    if level == "emergency":
        return "emergency_care"
    return level


def _triage_rank(level: str) -> int:
    canonical = _canonicalize_level(level)
    try:
        return _TRIAGE_SEVERITY_ORDER.index(canonical)
    except ValueError:
        # Unrecognized names keep their text and sit at the needs_assessment rung.
        return _TRIAGE_SEVERITY_ORDER.index("needs_assessment")


def _max_triage_level(*levels: str) -> str:
    if not levels:
        return "routine_care"
    winner = max(levels, key=_triage_rank)
    return _canonicalize_level(winner)


def _parse_condition_risks(graph_traversal: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not graph_traversal:
        return []
    raw = graph_traversal.get("condition_risks")
    if raw is None:
        raw = graph_traversal.get("conditionRisks")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        condition = str(item.get("condition") or "").strip()
        if not condition:
            continue
        row: dict[str, Any] = {
            "condition": condition,
            "score": float(item.get("risk_score") or item.get("riskScore") or 0.0),
            "path_count": int(item.get("path_count") or item.get("pathCount") or 0),
        }
        if item.get("posterior") is not None:
            row["posterior"] = float(item["posterior"])
        out.append(row)
    return out


def _evidence_factors_from_audit(
    factor_matching_audit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not factor_matching_audit:
        return []
    out: list[dict[str, Any]] = []
    for entry in factor_matching_audit.get("matched") or []:
        if not isinstance(entry, dict):
            continue
        factor = str(entry.get("factor_name") or "").strip()
        if not factor:
            continue
        item = entry.get("checklist_item") or {}
        out.append(
            {
                "factor": factor,
                "checklist_id": str(item.get("id") or ""),
                "checklist_text": str(item.get("text") or ""),
                "match_method": str(entry.get("match_method") or ""),
                "match_score": float(entry.get("match_score") or 0.0),
            }
        )
    return out


def _unmatched_rows_from_audit(
    factor_matching_audit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not factor_matching_audit:
        return []
    out: list[dict[str, Any]] = []
    for entry in factor_matching_audit.get("unmatched") or []:
        if not isinstance(entry, dict):
            continue
        item = entry.get("checklist_item") or {}
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        out.append(
            {
                "text": text,
                "kind": str(item.get("kind") or ""),
                "label": str(item.get("label") or ""),
                "checklist_id": str(item.get("id") or ""),
            }
        )
    return out


def _string_list(item: dict[str, Any], *keys: str) -> list[str] | None:
    """Return a cleaned name list, or None when none of ``keys`` are present."""
    for key in keys:
        if key not in item:
            continue
        raw = item.get(key) or []
        if not isinstance(raw, list):
            return []
        return [str(name).strip() for name in raw if str(name).strip()]
    return None


def _convergence_by_condition(
    graph_traversal: dict[str, Any] | None,
) -> dict[str, tuple[list[str], list[str]]]:
    """Scoring factors and specific factors for conditions that recorded them.

    A condition with no ``scoring_factors`` key is omitted. Missing detail
    must not count as a red-flag hit.
    """
    if not graph_traversal:
        return {}
    raw = graph_traversal.get("condition_traversals")
    if raw is None:
        raw = graph_traversal.get("conditionTraversals")
    if not isinstance(raw, list):
        return {}
    out: dict[str, tuple[list[str], list[str]]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        condition = str(item.get("condition") or "").strip()
        if not condition:
            continue
        scoring = _string_list(item, "scoring_factors", "scoringFactors")
        if scoring is None:
            continue
        specific = _string_list(item, "specific_factors", "specificFactors") or []
        out[condition] = (scoring, specific)
    return out


def _red_flag_hits(
    ranked: list[dict[str, Any]],
    convergence: dict[str, tuple[list[str], list[str]]],
) -> list[dict[str, Any]]:
    """Red flags with 3 unique scoring factors, or one is_specific factor.

    Factors are not added across conditions. Acuity tier first, then score.
    """
    hits: list[dict[str, Any]] = []
    for row in ranked:
        condition = str(row.get("condition") or "")
        if condition not in _RED_FLAG_CONDITIONS:
            continue
        detail = convergence.get(condition)
        if detail is None:
            continue
        scoring, specific = detail
        names = list(dict.fromkeys([*scoring, *specific]))
        if len(names) >= _MIN_CONVERGING_FACTORS or specific:
            hits.append(row)
    hits.sort(
        key=lambda row: (
            -_triage_rank(_level_for_leading(str(row.get("condition") or ""))),
            -float(row.get("score") or 0.0),
            str(row.get("condition")),
        )
    )
    return hits


_BAYESIAN_ACTIONS: frozenset[str] = frozenset(
    {"routine_care", "urgent_care", "emergency_care"}
)


def _bayesian_brief(
    *,
    ranked: list[dict[str, Any]],
    evidence_factors: list[dict[str, Any]],
    unmatched_rows: list[dict[str, Any]],
    critical_unmatched: list[dict[str, Any]],
    matched_factors: list[str] | None,
    primary: str | None,
    level: str | None,
) -> dict[str, Any]:
    """Trust the route. Do not apply the three-factor bar or read a posterior as a score."""
    chosen = (primary or "").strip() or MECHANICAL_CONDITION
    action = (level or "").strip()
    if action not in _BAYESIAN_ACTIONS:
        raise ValueError(
            f"Bayesian brief requires a route action, got {action!r}"
        )
    posterior = None
    for row in ranked:
        if row.get("condition") == chosen and row.get("posterior") is not None:
            posterior = float(row["posterior"])
            break
    factor_names = list(matched_factors or [])
    summary = f"Bayesian disposition selects {chosen} at {action}."
    if factor_names:
        summary += f" Matched factors: {', '.join(factor_names)}."
    if critical_unmatched:
        summary += (
            f" {len(critical_unmatched)} checklist row(s) did not map to graph factors."
        )
    return {
        "inference_mode": "bayesian",
        "primary_condition": chosen,
        "primary_score": 0.0,
        "posterior": posterior,
        "ranked_conditions": ranked,
        "matched_factors": factor_names,
        "evidence_factors": evidence_factors,
        "unmatched_checklist_rows": unmatched_rows,
        "critical_unmatched_rows": critical_unmatched,
        "minimum_triage_level": action,
        "converged_conditions": [],
        "graph_minimum_triage_level": action,
        "agent_triage_level": None,
        "agent_triage_reason": "",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
        "insufficient_evidence": bool(critical_unmatched),
        "time_critical_unknown": False,
        "decline_to_advise": False,
        "authoritative_summary": summary,
    }


def _is_critical_unmatched(row: dict[str, Any]) -> bool:
    kind = str(row.get("kind") or "").casefold()
    text = str(row.get("text") or "").casefold()
    if kind in _CRITICAL_UNMATCHED_KINDS and any(h in text for h in _TRAUMA_TEXT_HINTS):
        return True
    if kind == "provocative":
        return True
    return False


def build_disposition_brief(
    *,
    graph_traversal: dict[str, Any] | None,
    factor_matching_audit: dict[str, Any] | None,
    clinical_checklist: list[dict[str, Any]] | None = None,
    candidate_conditions: list[str] | None = None,
    matched_factors: list[str] | None = None,
    inference_mode: str = "deterministic",
    question_reason: str | None = None,
    bayesian_primary: str | None = None,
    bayesian_level: str | None = None,
) -> dict[str, Any]:
    """
    Build a machine-readable brief from graph traversal output and factor audit.

    The generator must treat ``primary_condition`` and ``minimum_triage_level``
    as authoritative unless ``insufficient_evidence`` is true.
    """
    _ = clinical_checklist  # reserved for future graph-coverage gates
    ranked = _parse_condition_risks(graph_traversal)
    if not ranked and candidate_conditions:
        ranked = [
            {"condition": name, "score": float(len(candidate_conditions) - i), "path_count": 0}
            for i, name in enumerate(candidate_conditions)
        ]

    score_leader = ranked[0]["condition"] if ranked else None
    score_leader_value = ranked[0]["score"] if ranked else 0.0
    nothing_ranked = not ranked

    evidence_factors = _evidence_factors_from_audit(factor_matching_audit)
    unmatched_rows = _unmatched_rows_from_audit(factor_matching_audit)
    critical_unmatched = [r for r in unmatched_rows if _is_critical_unmatched(r)]

    deterministic = inference_mode in _DETERMINISTIC_INFERENCE
    if inference_mode == "bayesian":
        return _bayesian_brief(
            ranked=ranked,
            evidence_factors=evidence_factors,
            unmatched_rows=unmatched_rows,
            critical_unmatched=critical_unmatched,
            matched_factors=matched_factors,
            primary=bayesian_primary,
            level=bayesian_level,
        )

    hits = (
        _red_flag_hits(ranked, _convergence_by_condition(graph_traversal))
        if deterministic
        else []
    )
    converged_conditions: list[str] = []
    if hits:
        primary = str(hits[0]["condition"])
        primary_score = float(hits[0]["score"])
        converged_conditions = [str(h["condition"]) for h in hits]
        converged_floor = _max_triage_level(
            *(_level_for_leading(str(h["condition"])) for h in hits)
        )
        minimum_triage_level = _max_triage_level(
            _level_for_leading(primary), converged_floor
        )
    elif nothing_ranked or (
        deterministic and score_leader in _RED_FLAG_CONDITIONS
    ):
        # No ranked condition, or a red flag that did not meet the bar.
        # Everyone in this app already has back pain, so assume mechanical.
        primary = MECHANICAL_CONDITION
        mechanical = next(
            (row for row in ranked if row["condition"] == MECHANICAL_CONDITION),
            None,
        )
        primary_score = float(mechanical["score"]) if mechanical else 0.0
        minimum_triage_level = "routine_care"
    elif score_leader in _RED_FLAG_CONDITIONS:
        # Non-deterministic path: the convergence bar is not applied.
        primary = score_leader
        primary_score = score_leader_value
        minimum_triage_level = _level_for_leading(str(score_leader))
    else:
        # Mechanical rank-1 stays routine care. Every other leading name is
        # urgent care.
        primary = score_leader
        primary_score = score_leader_value
        minimum_triage_level = _level_for_leading(str(primary or ""))

    time_critical_unknown = (question_reason or "") == "insufficient_info_time_critical"
    insufficient = (
        bool(critical_unmatched)
        or time_critical_unknown
        or (nothing_ranked and not (matched_factors or []))
    )

    summary_parts: list[str] = []
    if time_critical_unknown:
        summary_parts.append(
            "Intake ended with unanswered time-critical CES/AAA/DVT factors; "
            "do not advise self-care or a mechanical cause."
        )
    if score_leader:
        summary_parts.append(
            f"Graph rank #1 is {score_leader} (score {score_leader_value:.1f})."
        )
    if matched_factors:
        summary_parts.append(f"Matched factors: {', '.join(matched_factors)}.")
    if critical_unmatched:
        summary_parts.append(
            f"{len(critical_unmatched)} checklist row(s) did not map to graph factors."
        )
    if not summary_parts:
        summary_parts.append("No ranked conditions; use conservative triage wording.")

    return {
        "inference_mode": inference_mode,
        "primary_condition": primary,
        "primary_score": round(primary_score, 3),
        "ranked_conditions": ranked,
        "matched_factors": list(matched_factors or []),
        "evidence_factors": evidence_factors,
        "unmatched_checklist_rows": unmatched_rows,
        "critical_unmatched_rows": critical_unmatched,
        "minimum_triage_level": minimum_triage_level,
        "converged_conditions": converged_conditions,
        "graph_minimum_triage_level": minimum_triage_level,
        "agent_triage_level": None,
        "agent_triage_reason": "",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
        "insufficient_evidence": insufficient,
        "time_critical_unknown": time_critical_unknown,
        "decline_to_advise": time_critical_unknown,
        "authoritative_summary": " ".join(summary_parts),
    }


def format_brief_for_prompt(brief: dict[str, Any] | None) -> str:
    """Render the brief as a prompt block for disposition generation."""
    if not brief:
        return ""

    bayesian = brief.get("inference_mode") == "bayesian"
    lines = [
        "Graph disposition brief (AUTHORITATIVE — follow this for triage level and primary condition):",
        f"- Summary: {brief.get('authoritative_summary', '')}",
        f"- Primary condition: {brief.get('primary_condition') or '(none ranked)'}",
    ]
    # Posterior numbers stay off the prompt. Heuristic scores stay on the other paths.
    if not bayesian:
        lines.append(f"- Primary score: {brief.get('primary_score', 0)}")
    lines.extend(
        [
            f"- Minimum triage level: {brief.get('minimum_triage_level', 'needs_assessment')}",
            f"- Insufficient structured evidence: {bool(brief.get('insufficient_evidence'))}",
        ]
    )

    ranked = brief.get("ranked_conditions") or []
    if ranked:
        if bayesian:
            ranked_text = ", ".join(str(r.get("condition")) for r in ranked[:6])
        else:
            ranked_text = ", ".join(
                f"{r.get('condition')} ({float(r.get('score', 0)):.1f})" for r in ranked[:6]
            )
        lines.append(f"- Ranked conditions: {ranked_text}")

    factors = brief.get("matched_factors") or []
    if factors:
        lines.append(f"- Matched graph factors: {', '.join(factors)}")

    evidence = brief.get("evidence_factors") or []
    if evidence:
        prov = "; ".join(
            f"{e.get('factor')}←{e.get('checklist_text')!r}" for e in evidence[:8]
        )
        lines.append(f"- Factor provenance: {prov}")

    if brief.get("time_critical_unknown") or brief.get("decline_to_advise"):
        lines.append(
            "- Not enough information to advise: unanswered time-critical "
            "CES/AAA/DVT questions remain. Do NOT recommend self-care or a "
            "mechanical cause. Do not draft a clinical disposition. "
            "Recommend in-person assessment now."
        )
        return "\n".join(lines)

    lines.extend(
        [
            "- You MUST explain the primary condition using the matched factors above.",
            "- Do NOT base disposition primarily on a lower-ranked condition.",
            "- Conversation history is for tone and quotes only; do not override this brief.",
            "- Phrase this for the patient in everyday words. Do not output the triage level name.",
        ]
    )
    if brief.get("insufficient_evidence"):
        lines.append(
            "- Evidence is incomplete: recommend in-person assessment and note unmatched findings."
        )

    return "\n".join(lines)


def canonicalize_saved_session_briefs(data: dict[str, Any]) -> dict[str, Any]:
    """Map a stored ``emergency`` level to ``emergency_care``.

    Briefs written before that rename would otherwise fail closed. This does
    not re-split Fracture, Malignancy, or Infection.
    """

    def fix(brief: Any) -> None:
        if isinstance(brief, dict) and brief.get("minimum_triage_level") == "emergency":
            brief["minimum_triage_level"] = "emergency_care"

    fix(data.get("disposition_brief"))
    history = data.get("disposition_history")
    if isinstance(history, list):
        for row in history:
            if isinstance(row, dict):
                fix(row.get("disposition_brief"))
    return data


def decline_to_advise_text(brief: dict[str, Any] | None) -> str | None:
    """Insufficient-info response, or None when the LLM may still draft.

    From ``voice_locked`` upward the sentence may be reworded. The obligations
    stay the canned ones. Generator failure does not use this helper.
    """
    if brief and (brief.get("time_critical_unknown") or brief.get("decline_to_advise")):
        from app.services.locked_voice import insufficient_info_patient_text

        return insufficient_info_patient_text()
    return None


def build_disposition_brief_from_state(state: dict[str, Any]) -> dict[str, Any]:
    """Build a brief from orchestrator ``ChatState`` fields after graph traversal."""
    graph = state.get("graph_traversal")
    inference = "deterministic"
    bayesian_primary = None
    bayesian_level = None
    if isinstance(graph, dict):
        inference = str(graph.get("inference") or inference)
        if inference == "bayesian":
            bayesian_primary = graph.get("bayesian_primary_condition")
            bayesian_level = graph.get("bayesian_triage_level")
    return build_disposition_brief(
        graph_traversal=graph if isinstance(graph, dict) else None,
        factor_matching_audit=state.get("factor_matching_audit"),
        clinical_checklist=state.get("clinical_checklist") or [],
        candidate_conditions=state.get("candidate_conditions"),
        matched_factors=state.get("matched_factors"),
        inference_mode=inference,
        question_reason=state.get("question_reason"),
        bayesian_primary=str(bayesian_primary) if bayesian_primary else None,
        bayesian_level=str(bayesian_level) if bayesian_level else None,
    )
