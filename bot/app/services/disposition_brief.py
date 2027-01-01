"""Disposition evidence brief for AMIE Step 2 / Step 3 (AMIE-KG, AMIE LLM, Free LLM, and Bayesian-assisted modes)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.schemas import ALLOWED_DISPOSITION_ACTIONS

MECHANICAL_CONDITION = "Non-specific Mechanical Cause"

# needs_assessment is only an internal rank for an unrecognized name.
_TRIAGE_SEVERITY_ORDER: tuple[str, ...] = (
    "routine_care",
    "needs_assessment",
    "urgent_care",
    "emergency_care",
)

_CRITICAL_UNMATCHED_KINDS: frozenset[str] = frozenset(
    {"provocative", "trigger", "symptom_severity", "comorbidities", "ner_entity"}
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


def _triage_rank(level: str) -> int:
    try:
        return _TRIAGE_SEVERITY_ORDER.index(level)
    except ValueError:
        return _TRIAGE_SEVERITY_ORDER.index("needs_assessment")


def _parse_condition_risks(graph_traversal: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not graph_traversal:
        return []
    raw = graph_traversal.get("condition_risks")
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
            "score": float(item.get("risk_score") or 0.0),
            "path_count": int(item.get("path_count") or 0),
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


def _bayesian_brief(
    *,
    ranked: list[dict[str, Any]],
    evidence_factors: list[dict[str, Any]],
    unmatched_rows: list[dict[str, Any]],
    critical_unmatched: list[dict[str, Any]],
    matched_factors: Sequence[str] | None,
    primary: str | None,
    level: str | None,
    posteriors: Mapping[str, float] | None = None,
    bayesian_drivers: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build a Bayesian-assisted brief recording Step 2's decision alongside BN posteriors/drivers.

    Posteriors and drivers are stored strictly for audit and session logging—never
    rendered into patient-facing Step 3 prompts.
    """
    chosen = (primary or "").strip() or MECHANICAL_CONDITION
    action = (level or "").strip()
    if action not in ALLOWED_DISPOSITION_ACTIONS:
        raise ValueError(
            f"Bayesian brief requires a valid triage action, got {action!r}"
        )
    posterior = None
    if posteriors is not None and chosen in posteriors:
        posterior = float(posteriors[chosen])
    else:
        for row in ranked:
            if row.get("condition") == chosen and row.get("posterior") is not None:
                posterior = float(row["posterior"])
                break
    factor_names = list(matched_factors or [])
    summary = f"Bayesian-assisted disposition selects {chosen} at {action}."
    if factor_names:
        summary += f" Matched factors: {', '.join(factor_names)}."
    if critical_unmatched:
        summary += (
            f" {len(critical_unmatched)} checklist row(s) did not map to graph factors."
        )
    brief: dict[str, Any] = {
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
        "triage_level": action,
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
    if posteriors is not None:
        brief["posteriors"] = {str(k): float(v) for k, v in posteriors.items()}
    if bayesian_drivers:
        brief["bayesian_drivers"] = {
            str(cond): [dict(entry) for entry in rows]
            for cond, rows in bayesian_drivers.items()
            if rows
        }
    return brief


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
    candidate_conditions: Sequence[str] | None = None,
    matched_factors: Sequence[str] | None = None,
    inference_mode: str = "amie_kg",
    question_reason: str | None = None,
    bayesian_primary: str | None = None,
    bayesian_level: str | None = None,
    concluded_condition: str | None = None,
    triage_level: str | None = None,
    graph_minimum_triage_level: str | None = None,
    agent_triage_level: str | None = None,
    triage_escalated_by_agent: bool = False,
    agent_below_floor_clamped: bool = False,
    agent_triage_reason: str = "",
    cited_factors: Sequence[str] | None = None,
    posteriors: Mapping[str, float] | None = None,
    bayesian_drivers: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build a machine-readable disposition brief for Step 2 / Step 3.

    In default ``amie_kg`` mode (and legacy alias ``llm``), ``primary_condition``
    and ``minimum_triage_level`` stay blank unless Step 2 supplies
    ``concluded_condition`` / ``triage_level``. In ``bayesian`` mode, Step 2's
    concluded condition and triage level are recorded alongside advisory BN
    posteriors and moving-answer drivers.
    """
    _ = clinical_checklist
    raw_mode = (inference_mode or "amie_kg").strip().lower()
    effective_mode = "amie_kg" if raw_mode in {"", "llm"} else raw_mode
    ranked = _parse_condition_risks(graph_traversal)
    if not ranked and candidate_conditions:
        ranked = [
            {"condition": name, "score": 0.0, "path_count": 0}
            for name in sorted(dict.fromkeys(candidate_conditions))
        ]

    evidence_factors = _evidence_factors_from_audit(factor_matching_audit)
    unmatched_rows = _unmatched_rows_from_audit(factor_matching_audit)
    critical_unmatched = [r for r in unmatched_rows if _is_critical_unmatched(r)]
    factor_names = list(matched_factors or [])

    if effective_mode == "bayesian":
        brief = _bayesian_brief(
            ranked=ranked,
            evidence_factors=evidence_factors,
            unmatched_rows=unmatched_rows,
            critical_unmatched=critical_unmatched,
            matched_factors=factor_names,
            primary=bayesian_primary or concluded_condition,
            level=bayesian_level or triage_level,
            posteriors=posteriors,
            bayesian_drivers=bayesian_drivers,
        )
    else:
        time_critical_unknown = (question_reason or "") == "insufficient_info_time_critical"
        insufficient = (
            bool(critical_unmatched)
            or time_critical_unknown
            or (not ranked and not factor_names)
        )

        touched_names = [str(r["condition"]) for r in ranked if r.get("condition")]
        summary_parts: list[str] = []
        if time_critical_unknown:
            summary_parts.append(
                "Intake ended with unanswered time-critical factors; "
                "do not advise self-care or a mechanical cause."
            )
        if touched_names:
            summary_parts.append(f"Touched conditions: {', '.join(touched_names)}.")
        if factor_names:
            summary_parts.append(f"Matched factors: {', '.join(factor_names)}.")
        if critical_unmatched:
            summary_parts.append(
                f"{len(critical_unmatched)} checklist row(s) did not map to graph factors."
            )
        if not summary_parts:
            summary_parts.append(
                "No graph factors matched; reason from the checklist and ontology."
            )

        brief = {
            "inference_mode": effective_mode,
            "primary_condition": "",
            "primary_score": 0.0,
            "ranked_conditions": ranked,
            "matched_factors": factor_names,
            "evidence_factors": evidence_factors,
            "unmatched_checklist_rows": unmatched_rows,
            "critical_unmatched_rows": critical_unmatched,
            "minimum_triage_level": "",
            "converged_conditions": [],
            "graph_minimum_triage_level": "",
            "agent_triage_level": None,
            "agent_triage_reason": "",
            "triage_escalated_by_agent": False,
            "agent_below_floor_clamped": False,
            "insufficient_evidence": insufficient,
            "time_critical_unknown": time_critical_unknown,
            "decline_to_advise": time_critical_unknown,
            "authoritative_summary": " ".join(summary_parts),
        }

    if concluded_condition is not None:
        brief["primary_condition"] = concluded_condition
    if triage_level is not None:
        brief["minimum_triage_level"] = triage_level
        brief["triage_level"] = triage_level
    if graph_minimum_triage_level is not None:
        brief["graph_minimum_triage_level"] = graph_minimum_triage_level
    if agent_triage_level is not None:
        brief["agent_triage_level"] = agent_triage_level
    if triage_escalated_by_agent:
        brief["triage_escalated_by_agent"] = True
    if agent_below_floor_clamped:
        brief["agent_below_floor_clamped"] = True
    if agent_triage_reason:
        brief["agent_triage_reason"] = agent_triage_reason
    if cited_factors is not None:
        brief["cited_factors"] = list(cited_factors)
    return brief
