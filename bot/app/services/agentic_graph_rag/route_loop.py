"""Unified two-step ``route`` conversation loop (:func:`run_route_turn`).

Execution phases per active intake turn:
1. **Commit phase** — the model may invoke bounded read-only graph tools
   (``get_matched_factors``, ``list_touched_conditions``, ``get_factor_paths``,
   ``get_condition_evidence``) and ``update_checklist`` (:mod:`route_chart`), then
   commits JSON ``{"question_mode": bool, ...}`` with no ``patient_response`` or
   ``final_answer``.
2. **Supervision** — :func:`supervise_commit` enforces ``max_questions``, HPI floor
   coverage, ``deterministic`` vs. ``bayesian`` neighbourhood rules, closing-symptom
   checks, and 3-slot bundle legality.
3. **Reply phase** — on ``advise``, local Chroma + structural GraphRAG + heuristic or
   Bayesian inference build ``disposition_brief`` before the model writes
   ``{"patient_response", "named_factors", "named_conditions", "cited_chunk_ids"}``.
   On ``ask``, single-target context (clarification or unusable-answer notice) and
   recorded chart context are paired with ``decision.planned_text`` so Step 2 composes
   acknowledgement and contextual follow-up questioning together.
4. **Verification & failure lock** — :mod:`app.services.wording_checks` validates
   acuity obligations, banned tokens, and factor/condition provenance (allowing up to
   ``settings.route_max_repair_calls`` repairs). Any protocol, tool, timeout, budget,
   or post-repair wording failure sets ``generator_failed=True`` and emits
   ``GENERATOR_SYSTEM_FAILURE_TEXT`` (never clinical level-fallback copy).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable

from app.services.agentic_graph_rag.json_utils import _first_json_object
from app.services.agentic_graph_rag.route_supervisor import RouteDecision, supervise_commit
from app.services.agentic_graph_rag.schemas import AgentStep, AgentTrace, ToolCall, ToolResult
from app.services.graphrag.inference import BayesianNotConfiguredError

Model = Callable[[list[dict[str, str]]], str]
_log = logging.getLogger(__name__)

_GRAPH_TOOLS = (
    "get_matched_factors",
    "list_touched_conditions",
    "get_factor_paths",
    "get_condition_evidence",
)
_UNUSABLE_NOTICE_RE = re.compile(
    r"\b(?:sorry|understand|unclear|couldn'?t|could\s+not|didn'?t|did\s+not|usable|valid|again|rephrase)\b",
    re.I,
)

_ROUTE_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient_response": {"type": "string"},
        "named_factors": {"type": "array", "items": {"type": "string"}},
        "named_conditions": {"type": "array", "items": {"type": "string"}},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "patient_response",
        "named_factors",
        "named_conditions",
        "cited_chunk_ids",
    ],
}

_ROUTE_ADVISE_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "triage_level": {
            "type": "string",
            "enum": ["routine_care", "urgent_care", "emergency_care"],
        },
        "triage_level_reason": {"type": "string"},
        "patient_response": {"type": "string"},
        "named_factors": {"type": "array", "items": {"type": "string"}},
        "named_conditions": {"type": "array", "items": {"type": "string"}},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "triage_level",
        "triage_level_reason",
        "patient_response",
        "named_factors",
        "named_conditions",
        "cited_chunk_ids",
    ],
}

_VALID_AGENT_TRIAGE_LEVELS = frozenset({"routine_care", "urgent_care", "emergency_care"})

_ADVISE_REPLY_JSON_CONTRACT = (
    "Return ONLY a JSON object with exact keys "
    '{"triage_level": "<routine_care|urgent_care|emergency_care>", '
    '"triage_level_reason": "<brief rationale>", '
    '"patient_response": "<message to the patient>", '
    '"named_factors": [], "named_conditions": [], "cited_chunk_ids": []}. '
    "Do not include question_mode, slot_being_asked, slots_being_asked, or asked_factor."
)

_REPLY_JSON_CONTRACT = (
    "Return ONLY a JSON object with exact keys "
    '{"patient_response": "<message to the patient>", '
    '"named_factors": [], "named_conditions": [], "cited_chunk_ids": []}. '
    "Do not include question_mode, slot_being_asked, slots_being_asked, or asked_factor."
)


class _StopLoop(Exception):
    def __init__(self, status: str, raw: str = "") -> None:
        self.status = status
        self.raw = raw
        super().__init__(status)


def run_route_turn(state: dict[str, Any], *, model: Model | None = None) -> dict[str, Any]:
    """Run one route turn. ``model`` injects scripted replies in tests."""
    from app.config import _normalize_disposition_mode, settings

    if state.get("risk_hits"):
        return state

    caller = model or _default_model
    trace = AgentTrace(
        mode="route",
        max_steps=int(settings.route_max_model_calls),
        available_tools=[*_GRAPH_TOOLS, "update_checklist"],
        disposition_mode=_normalize_disposition_mode(
            str(state.get("disposition_mode") or settings.disposition_mode)
        ),
    )
    started = time.monotonic()
    try:
        _loop(state, trace, caller, started)
    except _StopLoop as stop:
        return _fail(state, trace, stop.status, stop.raw)
    except BayesianNotConfiguredError as exc:
        trace.notes.append(f"tool_error:{exc}")
        return _fail(state, trace, "tool_error", str(exc))
    except TimeoutError:
        return _fail(state, trace, "timeout")
    return state


def _loop(state: dict[str, Any], trace: AgentTrace, model: Model, started: float) -> None:
    from app.config import settings
    from app.orchestrator.topic_choice import suggestion_rows
    from app.services.agentic_graph_rag.route_supervisor import _ranked
    from app.triage_profiles import load_ontology_for_profile, profile_from_state

    profile = profile_from_state(state)
    ontology = load_ontology_for_profile(profile)
    coverage = state.get("coverage") or {}
    ranked = _ranked(
        state,
        coverage,
        dict(state.get("factor_states") or {}),
        list(state.get("matched_factors") or []),
        profile,
        str(state.get("disposition_mode") or settings.disposition_mode),
        ontology,
    )
    suggestions = suggestion_rows(list(ranked))
    messages = _history_with_opening(state, _opening_prompt(state, suggestions))
    seen: set[str] = set()
    counts = {name: 0 for name in _GRAPH_TOOLS}
    counts["update_checklist"] = 0
    graph_calls = 0
    decision: RouteDecision | None = None
    phase = "commit"

    while True:
        raw = _model_call(messages, model, trace, started, phase=phase)
        obj = _first_json_object(raw or "")
        if not isinstance(obj, dict):
            status = "invalid_commit" if phase == "commit" else "invalid_reply"
            raise _StopLoop(status, raw or "")
        if "final_answer" in obj:
            raise _StopLoop("invalid_commit" if phase == "commit" else "invalid_reply", raw or "")

        if phase == "commit" and obj.get("action"):
            _tool_step(
                state,
                trace,
                obj,
                seen=seen,
                counts=counts,
                graph_calls=graph_calls,
                raw=raw or "",
            )
            graph_calls = _graph_calls(trace)
            messages.append({"role": "assistant", "content": raw or ""})
            observation = trace.steps[-1].result.observation if trace.steps[-1].result else ""
            messages.append({"role": "user", "content": f"OBSERVATION: {observation}"})
            continue

        if phase == "commit":
            decision = supervise_commit(state, obj)
            trace.steps.append(
                AgentStep(step=len(trace.steps) + 1, raw=raw or "", status="commit", thought=decision.action)
            )
            if decision.action == "invalid_commit":
                raise _StopLoop("invalid_commit", raw or "")
            if decision.action == "no_legal_ask":
                raise _StopLoop("tool_error", "no_legal_ask")
            if decision.action in ("insufficient_info", "advise"):
                from app.orchestrator.closing_prompt import (
                    apply_closing_prompt,
                    offer_closing_prompt,
                )

                if offer_closing_prompt(state):
                    apply_closing_prompt(
                        state,
                        insufficient=(decision.action == "insufficient_info"),
                    )
                    trace.status = "ok"
                    trace.stop_reason = "closing_symptom_prompt"
                    state["agent_trace"] = trace.compact()
                    return
            if decision.action == "insufficient_info":
                _finish_insufficient(state, trace, decision)
                return
            canonical_commit = _canonical_commit_json(decision)
            if decision.action == "advise":
                brief = _build_route_brief(state)
                observation = _brief_observation(brief, state)
                trace.notes.append("brief_observation:" + observation)
                phase = "advise_reply"
                notes = str(state.get("checklist_notes") or "").strip()[
                    : int(settings.route_max_notes_chars)
                ]
                messages.append({"role": "assistant", "content": canonical_commit})
                messages.append(
                    {
                        "role": "user",
                        "content": _build_advise_reply_prompt(brief, observation, notes),
                    }
                )
                continue
            phase = "reply"
            messages.append({"role": "assistant", "content": canonical_commit})
            messages.append(
                {
                    "role": "user",
                    "content": _build_ask_reply_prompt(state, decision),
                }
            )
            continue

        assert decision is not None
        reply, named_factors, named_conditions, cited, agent_triage_level, agent_triage_reason = _parse_reply(
            obj
        )
        if reply is None:
            raise _StopLoop("invalid_reply", raw or "")
        if decision.action == "advise":
            brief = state.get("disposition_brief")
            if isinstance(brief, dict):
                _apply_agent_triage_level(
                    brief,
                    trace,
                    agent_level=agent_triage_level,
                    agent_reason=agent_triage_reason,
                )
                state["disposition_brief"] = brief
        max_chars = _max_reply_chars(decision)
        if len(reply) > max_chars * 4:
            raise _StopLoop("invalid_reply", raw or "")
        text, failures, status = _worded_reply(
            state,
            trace,
            decision,
            reply,
            messages,
            model,
            started,
            raw or "",
        )
        _store_provenance(
            state,
            trace,
            named_factors=named_factors,
            named_conditions=named_conditions,
            cited_chunk_ids=cited,
        )
        trace.status = status  # type: ignore[assignment]
        trace.stop_reason = "ask" if decision.action == "ask" else "advise"
        trace.steps.append(AgentStep(step=len(trace.steps) + 1, raw=raw or "", status=status))
        _publish(state, trace, decision, text, failures, status)
        return


def route_tool_context(state: dict[str, Any]):
    """Tool inputs for one route graph call.

    Affirmed ``factor_states`` are the matched-factor list. Ask turns clear
    ``state["matched_factors"]``, so that list is not passed through.
    """
    from pydantic import ValidationError

    from app.schemas import ChecklistItem
    from app.services.agentic_graph_rag.tools import ToolContext
    from app.services.rag.factor_matcher import match_checklist_to_factors
    from app.services.rag.factor_polarity import FACTOR_STATE_AFFIRMED
    from app.triage_profiles import load_ontology_for_profile, profile_from_state

    affirmed_factors = [
        name
        for name, pol in (state.get("factor_states") or {}).items()
        if pol == FACTOR_STATE_AFFIRMED
    ]
    checklist_items: list[ChecklistItem] = []
    for row in state.get("clinical_checklist") or []:
        if not isinstance(row, dict):
            continue
        try:
            checklist_items.append(ChecklistItem.model_validate(row))
        except ValidationError as exc:
            _log.warning(
                "route tool context skipped invalid checklist row (%s error(s))",
                len(exc.errors()),
            )
            continue
    checklist_matches = match_checklist_to_factors(
        checklist_items,
        source_message=None,
    )
    return ToolContext(
        checklist=list(state.get("clinical_checklist") or []),
        chunk_matches=[],
        ontology=load_ontology_for_profile(profile_from_state(state)),
        query=str(state.get("message") or ""),
        precomputed_matched_factors=affirmed_factors,
        precomputed_factor_matches=checklist_matches,
    )


def _tool_step(
    state: dict[str, Any],
    trace: AgentTrace,
    obj: dict[str, Any],
    *,
    seen: set[str],
    counts: dict[str, int],
    graph_calls: int,
    raw: str,
) -> None:
    from app.config import settings
    from app.services.agentic_graph_rag.route_chart import apply_route_chart_write
    from app.services.agentic_graph_rag.tools import INTAKE_TOOL_NAMES, invoke_tool

    name = str(obj.get("action") or "").strip()
    arguments = obj.get("action_input") if isinstance(obj.get("action_input"), dict) else {}
    # Reject exact duplicate (tool, args) calls in-memory without charging tool budgets,
    # and forbid search_evidence on route turns so raw Chroma snippets stay out of prompts.
    key = name + "\n" + json.dumps(arguments, sort_keys=True, default=str)
    if key in seen:
        result = ToolResult(
            name=name,
            ok=True,
            observation="duplicate_call rejected",
            error="duplicate_call",
        )
        trace.steps.append(
            AgentStep(
                step=len(trace.steps) + 1,
                raw=raw,
                status="duplicate",
                action=ToolCall(name=name, arguments=arguments),
                result=result,
            )
        )
        return
    seen.add(key)

    if name == "search_evidence" or (name not in INTAKE_TOOL_NAMES and name != "update_checklist"):
        raise _StopLoop("tool_error", raw)

    if name == "update_checklist":
        if counts["update_checklist"] >= int(settings.route_max_checklist_write_calls):
            _append_limit_step(
                trace,
                name=name,
                arguments=arguments,
                raw=raw,
                observation=(
                    f"Tool budget reached for {name}; emit your question_mode commit JSON now."
                ),
            )
            return
        counts["update_checklist"] += 1
        audit = apply_route_chart_write(state, list(arguments.get("operations") or []))
        observation = json.dumps(audit.get("log") or [])[: int(settings.route_max_observation_chars)]
        result = ToolResult(name=name, ok=True, observation=observation, data=audit)
    else:
        limit = _tool_limit(name)
        if counts[name] >= limit or graph_calls >= int(settings.route_max_graph_calls):
            _append_limit_step(
                trace,
                name=name,
                arguments=arguments,
                raw=raw,
                observation=(
                    f"Tool budget reached for {name}; emit your question_mode commit JSON now."
                ),
            )
            return
        counts[name] += 1
        call_args = dict(arguments)
        if name == "get_factor_paths" and isinstance(call_args.get("factors"), list):
            call_args["factors"] = call_args["factors"][: int(settings.route_max_factors_per_path_call)]
        ctx = route_tool_context(state)
        result = invoke_tool(name, call_args, ctx, allowed=INTAKE_TOOL_NAMES)
        if not result.ok:
            raise _StopLoop("tool_error", result.observation or raw)
        result.observation = (result.observation or "")[: int(settings.route_max_observation_chars)]
        _trim_paths(result)
    trace.steps.append(
        AgentStep(
            step=len(trace.steps) + 1,
            raw=raw,
            status="ok",
            action=ToolCall(name=name, arguments=arguments),
            result=result,
        )
    )


def _append_limit_step(
    trace: AgentTrace,
    *,
    name: str,
    arguments: dict[str, Any],
    raw: str,
    observation: str,
) -> None:
    result = ToolResult(
        name=name,
        ok=True,
        observation=observation,
        error="limit_reached",
    )
    trace.steps.append(
        AgentStep(
            step=len(trace.steps) + 1,
            raw=raw,
            status="limit",
            action=ToolCall(name=name, arguments=arguments),
            result=result,
        )
    )


def _graph_calls(trace: AgentTrace) -> int:
    return sum(
        1
        for step in trace.steps
        if step.action is not None and step.action.name in _GRAPH_TOOLS and step.status == "ok"
    )


def _tool_limit(name: str) -> int:
    from app.config import settings

    return {
        "get_matched_factors": int(settings.route_max_matched_factor_calls),
        "list_touched_conditions": int(settings.route_max_touched_condition_calls),
        "get_factor_paths": int(settings.route_max_factor_path_calls),
        "get_condition_evidence": int(settings.route_max_condition_evidence_calls),
    }[name]


def _trim_paths(result: ToolResult) -> None:
    from app.config import settings

    paths = result.data.get("paths") if isinstance(result.data, dict) else None
    if not isinstance(paths, list):
        return
    result.data["paths"] = paths[: int(settings.route_max_paths_per_result)]


def _worded_reply(
    state: dict[str, Any],
    trace: AgentTrace,
    decision: RouteDecision,
    reply: str,
    messages: list[dict[str, str]],
    model: Model,
    started: float,
    raw: str,
) -> tuple[str, list[str], str]:
    from app.config import settings

    text = _enforce_ask_text(state, decision, reply) if decision.action == "ask" else reply
    failures = _failures(state, trace, decision, text)
    if not failures:
        return text, [], "ok"
    trace.notes.append("wording_failed:" + ",".join(failures))
    if int(settings.route_max_repair_calls) < 1:
        raise _StopLoop("wording_failed", raw)
    messages.append({"role": "assistant", "content": raw})
    messages.append(
        {
            "role": "user",
            "content": _format_repair_prompt(state, decision, failures),
        }
    )
    repair_phase = "advise_reply" if decision.action == "advise" else "reply"
    repair_raw = _model_call(messages, model, trace, started, phase=repair_phase)
    repair_obj = _first_json_object(repair_raw or "")
    if not isinstance(repair_obj, dict):
        raise _StopLoop("wording_failed", repair_raw or "")
    repaired, _, _, _, agent_triage_level, agent_triage_reason = _parse_reply(repair_obj)
    if repaired is None:
        raise _StopLoop("wording_failed", repair_raw or "")
    if decision.action == "advise" and agent_triage_level is not None:
        brief = state.get("disposition_brief")
        if isinstance(brief, dict):
            _apply_agent_triage_level(
                brief,
                trace,
                agent_level=agent_triage_level,
                agent_reason=agent_triage_reason,
            )
            state["disposition_brief"] = brief
    repaired = _enforce_ask_text(state, decision, repaired) if decision.action == "ask" else repaired
    again = _failures(state, trace, decision, repaired)
    trace.steps.append(
        AgentStep(step=len(trace.steps) + 1, raw=repair_raw or "", status="recovered_after_repair")
    )
    if again:
        trace.notes.append("repair_failed:" + ",".join(again))
        raise _StopLoop("wording_failed", repair_raw or "")
    return repaired, failures, "recovered_after_repair"


def _format_repair_prompt(
    state: dict[str, Any], decision: RouteDecision, failures: list[str]
) -> str:
    from app.services.wording_checks import explain_advice_failures

    explained = explain_advice_failures(failures)
    if decision.action == "advise":
        lines = [
            "Rewrite the reply JSON. Fix these checks:",
            explained if explained.strip() else "\n".join(failures),
            _ADVISE_REPLY_JSON_CONTRACT,
        ]
        brief = state.get("disposition_brief") if isinstance(state.get("disposition_brief"), dict) else {}
        floor_level = str(
            brief.get("graph_minimum_triage_level") or brief.get("minimum_triage_level") or "routine_care"
        ).strip()
        lines.extend(_acuity_guidance_from_floor(floor_level))
        lines.append(
            "Do not introduce any clinical condition or red-flag factor name that is not "
            "explicitly affirmed in the brief observation or Checklist notes."
        )
        return "\n".join(lines)
    lines = [
        "Rewrite the reply JSON. Fix these checks:",
        explained if explained.strip() else "\n".join(failures),
        _REPLY_JSON_CONTRACT,
    ]
    if decision.action == "ask" and decision.planned_text:
        lines.append(f"Planned question: {decision.planned_text}")
    return "\n".join(lines)


def _max_reply_chars(decision: RouteDecision) -> int:
    from app.config import settings

    base = int(settings.route_max_reply_chars)
    if decision.action == "ask" and len(decision.asked_factors) > 1:
        return min(3200, max(base, 600 + 160 * len(decision.asked_factors)))
    return base


def _failures(state: dict[str, Any], trace: AgentTrace, decision: RouteDecision, text: str) -> list[str]:
    from app.services.agentic_graph_rag.provenance import (
        _explored_factors,
        _observed_and_denied,
        _path_lines,
    )
    from app.services.wording_checks import (
        advice_failures,
        intake_provenance_failures,
        patient_text_banned,
        question_recommends_care,
    )

    max_chars = _max_reply_chars(decision)
    observed, denied = _observed_and_denied(
        state.get("factor_states"),
        list(state.get("matched_factors") or []),
    )
    explored = _explored_factors(trace, observed=observed, denied=denied)
    path_lines = _path_lines(trace)
    notes = state.get("checklist_notes")
    if decision.action == "ask":
        failures: list[str] = []
        if len(text) > max_chars:
            failures.append(f"too_long:{max_chars}")
        if question_recommends_care(text) or patient_text_banned(text):
            failures.append("banned_patient_phrase")
        brief, _unusable, _ack = _ask_turn_context(state, decision, mutate=False)
        ask_paths = list(path_lines)
        provenance_text = text
        if brief:
            ask_paths.append(brief)
            if provenance_text.startswith(brief):
                provenance_text = provenance_text[len(brief) :].lstrip()
        if len(decision.asked_factors) > 1:
            provenance_text = "\n".join(
                line
                for line in provenance_text.splitlines()
                if not re.match(r"^\s*[-*•]\s+", line)
            )
        failures.extend(
            intake_provenance_failures(
                provenance_text,
                observed_factors=observed,
                denied_factors=denied,
                explored_factors=explored,
                path_lines=ask_paths,
                checklist_notes=notes,
            )
        )
        return failures
    brief = state.get("disposition_brief") if isinstance(state.get("disposition_brief"), dict) else {}
    failures = advice_failures(
        text,
        brief=brief,
        checklist_notes=notes if isinstance(notes, str) else None,
    )
    if len(text) > max_chars:
        failures.append(f"too_long:{max_chars}")
    ground = list(path_lines)
    ground.append(str(brief.get("primary_condition") or ""))
    matched = brief.get("matched_factors") or []
    if isinstance(matched, list):
        ground.extend(str(item) for item in matched)
    failures.extend(
        intake_provenance_failures(
            text,
            observed_factors=observed,
            denied_factors=denied,
            explored_factors=explored,
            path_lines=ground,
            checklist_notes=notes if isinstance(notes, str) else None,
        )
    )
    return failures


def _ask_turn_context(
    state: dict[str, Any],
    decision: RouteDecision,
    *,
    mutate: bool = False,
) -> tuple[str, bool, str]:
    """Resolve single-target ask context (clarification > unusable notice).

    Invariant: gated strictly to ``len(decision.slots) <= 1`` so bounded multi-slot
    chief-complaint bundles keep their clean ``I'd like to know more about ...`` lead-in.
    Acknowledgements are composed directly by Step 2 alongside the contextual question.
    """
    from app.services.intake_enricher import SLOT_REPLY_UNUSABLE

    if mutate:
        state["intake_ack"] = None
    if decision.action != "ask" or len(decision.slots) > 1:
        return "", False, ""
    brief = str(state.get("patient_question_brief") or "").strip()
    unusable = state.get("slot_reply") == SLOT_REPLY_UNUSABLE
    if brief:
        return brief, False, ""
    if unusable:
        return "", True, ""
    return "", False, ""


def _canonical_commit_json(decision: RouteDecision) -> str:
    """Serialize the supervised commit decision so Step 2 never sees an invalid guess."""
    if decision.action != "ask":
        return json.dumps({"question_mode": False})
    if len(decision.slots) > 1:
        payload: dict[str, Any] = {
            "question_mode": True,
            "slots_being_asked": list(decision.slots),
        }
        if decision.symptom_id:
            payload["symptom_id"] = decision.symptom_id
        return json.dumps(payload)
    if decision.slot:
        return json.dumps({"question_mode": True, "slot_being_asked": decision.slot})
    if len(decision.asked_factors) > 1:
        return json.dumps({"question_mode": True, "asked_factors": list(decision.asked_factors)})
    if decision.asked_factor:
        return json.dumps({"question_mode": True, "asked_factor": decision.asked_factor})
    return json.dumps({"question_mode": True})


def _acuity_wording_guidance(level: str) -> str:
    if level == "emergency_care":
        return (
            "Acuity wording: direct the patient to go to the emergency department or "
            "call emergency services now/immediately. Do not recommend urgent care, "
            "routine care, or self-care."
        )
    if level == "urgent_care":
        return (
            "Acuity wording: direct the patient to go to an urgent care clinic or book "
            "a same-day appointment today (include both urgent care/same-day appointment "
            "and today/same day). Do not recommend routine care or self-care. Mention "
            "the emergency department only inside a conditional 'If ...' safety-net sentence."
        )
    return (
        "Acuity wording: recommend routine care (include the exact phrase 'routine care' "
        "in your main recommendation), followed by a conditional 'If ...' safety-net "
        "sentence for new or worsening symptoms. Do not recommend urgent care or the "
        "emergency department outside a conditional 'If ...' sentence."
    )


def _acuity_guidance_from_floor(floor_level: str) -> list[str]:
    from app.services.disposition_brief import _triage_rank

    floor_rank = _triage_rank(floor_level)
    lines: list[str] = []
    for level in ("routine_care", "urgent_care", "emergency_care"):
        if _triage_rank(level) >= floor_rank:
            lines.append(_acuity_wording_guidance(level))
    return lines


def _build_advise_reply_prompt(brief: dict[str, Any], observation: str, notes: str = "") -> str:
    floor_level = str(
        brief.get("graph_minimum_triage_level") or brief.get("minimum_triage_level") or "routine_care"
    ).strip()
    parts = [
        "Write the reply JSON now.\n",
        f"{_ADVISE_REPLY_JSON_CONTRACT}\n",
        "Task: write a concise, professional triage recommendation grounded strictly in the "
        "brief observation and checklist notes below. The graph-derived floor (minimum urgency) "
        f"is {floor_level}: choose triage_level equal to or higher in urgency than this floor "
        "(never lower) and explain that choice in triage_level_reason, weighing primary_condition, "
        "graph paths, and checklist notes. Patient-facing wording must match the triage_level "
        "you choose. Never use abbreviations AAA, CES, or DVT, never state numeric probabilities "
        "or percentages, and do not name any clinical condition or red-flag factor as present "
        "unless it appears verbatim as affirmed in the brief observation or Checklist notes "
        "(describe any other patient-reported details in plain everyday words). List any canonical "
        "ontology factors, conditions, or chunk IDs you explicitly reference in named_factors, "
        "named_conditions, and cited_chunk_ids.\n",
        *_acuity_guidance_from_floor(floor_level),
        "Use only this brief observation.\n",
        observation,
    ]
    if notes.strip():
        parts.append(f"\nChecklist notes:\n{notes.strip()}")
    return "\n".join(parts)


def _ask_target_brief(state: dict[str, Any], decision: RouteDecision) -> str:
    from app.orchestrator.intake_slots import slot_intake_brief
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec
    from app.services.agentic_graph_rag.route_supervisor import _display_name

    if len(decision.slots) > 1:
        return ""
    if decision.slot:
        name = _display_name(state.get("coverage") or {}, decision.symptom_id)
        return slot_intake_brief(decision.slot, display_name=name)  # type: ignore[arg-type]
    if len(decision.asked_factors) > 1:
        items: list[str] = []
        for fname in decision.asked_factors:
            spec = get_factor_question_spec(fname)
            intent = spec.intent.strip() if spec is not None and spec.intent.strip() else fname
            items.append(f"- {intent}")
        seed_line = (
            f"Trigger finding from patient: {decision.bundle_seed_factor}\n"
            if decision.bundle_seed_factor
            else ""
        )
        return f"{seed_line}Items to confirm in one question:\n" + "\n".join(items)
    if decision.asked_factor:
        spec = get_factor_question_spec(decision.asked_factor)
        if spec is not None and spec.intent.strip():
            return spec.intent.strip()
        return decision.asked_factor
    return ""


def _build_ask_reply_prompt(state: dict[str, Any], decision: RouteDecision) -> str:
    """Build the reply-step prompt for an ask commit.

    Invariant: ``Planned question: {decision.planned_text}`` must remain the final line
    of every branch so offline eval fixtures and reply parsers can extract it reliably.
    """
    from app.config import settings
    from app.services.intake_enricher import UNUSABLE_REPLY_PREFIX

    brief, unusable, _ = _ask_turn_context(state, decision, mutate=True)
    notes = str(state.get("checklist_notes") or "").strip()[: int(settings.route_max_notes_chars)]
    target = _ask_target_brief(state, decision)
    context_lines: list[str] = []
    if target:
        context_lines.append(f"Target topic: {target}")
    if notes and len(decision.slots) <= 1:
        context_lines.append(f"Chart summary:\n{notes}")
    context_block = ("\n" + "\n".join(context_lines)) if context_lines else ""

    if len(decision.slots) > 1:
        header = (
            "Write the reply JSON now.\n"
            f"{_REPLY_JSON_CONTRACT}\n"
            "Task: ask the multi-part intake question naturally in patient_response, "
            "keeping the 'I'd like to know more about ...' lead-in and covering every "
            "planned slot without giving triage advice or mentioning clinical condition names."
        )
        return f"{header}\nPlanned question: {decision.planned_text}"

    base_rules = (
        "Do not give triage advice, mention clinical condition names or abbreviations "
        "(AAA, CES, DVT), or ask about medications or other health conditions unless "
        "comorbidities or one of the listed target items asks about them."
    )
    if len(decision.asked_factors) > 1:
        bundle_task = (
            "Task: write a concise, natural patient_response formatted with a bulleted "
            "list:\n"
            "1. Open with one lead-in line grounded in what the patient mentioned, e.g. "
            "'You mentioned <what they shared>, so I need to check if you have noticed "
            "any of the following:'\n"
            "2. List the items under Target topic as short, plain-English '- ' bullets "
            "(roughly 4-10 words per bullet, one newline-separated bullet per item or "
            "closely paired items such as fever/chills/night sweats; never copy "
            "parenthetical examples or clinician notes like 'if they mention it' or "
            "'asked without judgement').\n"
            "3. End with a short closing line inviting them to share which, if any, "
            f"apply, or say 'none'. {base_rules}"
        )
        if brief:
            return (
                f"Write the reply JSON now.\n{_REPLY_JSON_CONTRACT}\n"
                f"Include the clarification below first, then complete the task. {bundle_task}"
                f"{context_block}\n"
                f"Clarification to include before the question: {brief}\n"
                f"Planned question: {decision.planned_text}"
            )
        return (
            f"Write the reply JSON now.\n{_REPLY_JSON_CONTRACT}\n"
            f"{bundle_task}{context_block}\n"
            f"Planned question: {decision.planned_text}"
        )
    if brief:
        header = (
            "Write the reply JSON now.\n"
            f"{_REPLY_JSON_CONTRACT}\n"
            "Task: include the clarification below, then ask about the target topic "
            f"naturally in patient_response. {base_rules}"
        )
        return (
            f"{header}{context_block}\n"
            f"Clarification to include before the question: {brief}\n"
            f"Planned question: {decision.planned_text}"
        )
    if unusable:
        header = (
            "Write the reply JSON now.\n"
            f"{_REPLY_JSON_CONTRACT}\n"
            "Task: include the polite notice below, then re-ask the planned intake "
            f"question clearly in patient_response. {base_rules}"
        )
        return (
            f"{header}{context_block}\n"
            f"Polite notice to include before re-asking: {UNUSABLE_REPLY_PREFIX}\n"
            f"Planned question: {decision.planned_text}"
        )
    header = (
        "Write the reply JSON now.\n"
        f"{_REPLY_JSON_CONTRACT}\n"
        "Task: write a concise, natural patient_response that (1) optionally starts with "
        "one brief acknowledgement grounded strictly in what the patient just said (never "
        "inventing unstated causes, mechanisms, or diagnoses), and (2) asks about the "
        "target topic below. Adapt the wording of the planned question to fit what the "
        "patient already shared so the acknowledgement and question never repeat or "
        "contradict each other (for example, if they already described a time-of-day "
        "pattern, ask specifically whether anything else—such as a movement, position, "
        f"rest, or heat/ice—affects it). {base_rules}"
    )
    return f"{header}{context_block}\nPlanned question: {decision.planned_text}"


def _enforce_ask_text(state: dict[str, Any], decision: RouteDecision, text: str) -> str:
    from app.orchestrator.question_planner import (
        _has_question_sentence,
        _question_matches_factor,
    )
    from app.orchestrator.topic_choice import bundle_text_ok
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec
    from app.services.agentic_graph_rag.route_supervisor import _display_name
    from app.services.intake_enricher import UNUSABLE_REPLY_PREFIX, _content_words_over_3
    from app.services.intake_llm import _question_matches_slot

    if len(decision.slots) > 1:
        name = _display_name(state.get("coverage") or {}, decision.symptom_id)
        if not bundle_text_ok(text, decision.slots, name):
            return decision.planned_text
        return text

    brief, unusable, _ack = _ask_turn_context(state, decision, mutate=False)
    if len(decision.asked_factors) > 1:
        has_bullets = bool(re.search(r"(?:^|\n)\s*[-*•]\s+\S", text or ""))
        if not (_has_question_sentence(text) or has_bullets):
            return f"{brief}\n\n{decision.planned_text}".strip() if brief else decision.planned_text
        if brief and brief.casefold() not in text.casefold():
            brief_only = _content_words_over_3(brief) - _content_words_over_3(decision.planned_text)
            if not (brief_only and any(w in _content_words_over_3(text) for w in brief_only)):
                return f"{brief}\n\n{text}".strip()
        return text

    matched = True
    if decision.slot:
        matched = _question_matches_slot(text, decision.slot)  # type: ignore[arg-type]
    elif decision.asked_factor:
        spec = get_factor_question_spec(decision.asked_factor)
        matched = spec is not None and _question_matches_factor(text, spec)

    if not matched:
        if brief:
            return f"{brief} {decision.planned_text}".strip()
        if unusable:
            return f"{UNUSABLE_REPLY_PREFIX} {decision.planned_text}".strip()
        return decision.planned_text

    if brief:
        if brief.casefold() in text.casefold():
            return text
        brief_only = _content_words_over_3(brief) - _content_words_over_3(decision.planned_text)
        text_words = _content_words_over_3(text)
        if brief_only and any(w in text_words for w in brief_only):
            return text
        return f"{brief} {text}".strip()
    if unusable and not _UNUSABLE_NOTICE_RE.search(text):
        return f"{UNUSABLE_REPLY_PREFIX} {text}".strip()
    return text


def _publish(
    state: dict[str, Any],
    trace: AgentTrace,
    decision: RouteDecision,
    text: str,
    failures: list[str],
    status: str,
) -> None:
    from app.config import settings

    state["draft_response"] = text
    state["generator_failed"] = False
    state["question_mode"] = decision.question_mode
    state["question_reason"] = decision.question_reason
    state["topic_choice"] = decision.topic_choice
    state["wording_check"] = {"passed": True, "failures": list(failures), "fallback": False}
    if decision.question_reason.startswith("route:force:"):
        state["force_factor_ask"] = None
    if decision.action == "ask":
        state["slot_being_asked"] = decision.slot
        state["slots_being_asked"] = list(decision.slots)
        state["asked_factor"] = decision.asked_factor
        state["asked_factors"] = (
            list(decision.asked_factors)
            if decision.asked_factors
            else ([decision.asked_factor] if decision.asked_factor else [])
        )
        state["asked_bundle_condition"] = decision.bundle_condition
        state["next_question"] = text
        state["questions_asked"] = int(state.get("questions_asked") or 0) + 1
        if len(decision.slots) > 1:
            state["last_asked_slots"] = list(decision.slots)
            state["last_asked_slot"] = decision.slots[0]
        elif decision.slot:
            state["last_asked_slots"] = []
            state["last_asked_slot"] = decision.slot
        else:
            state["last_asked_slots"] = []
            state["last_asked_slot"] = None
        # Invariant: clear disposition-only evidence and graph fields on every ask turn
        # BEFORE computing intake_traversal so stale advice citations/graphs never carry
        # onto a question response, while sticky factor_states remain intact.
        state["evidence"] = []
        state["graph_traversal"] = None
        state["matched_factors"] = []
        state["candidate_conditions"] = []
        state["traversed_chunk_ids"] = []
        state["factor_matching_audit"] = None
        state["patient_question_brief"] = None
        if settings.graphrag_load:
            from app.services.graphrag.intake_traversal import intake_trace_from_state

            state["intake_traversal"] = intake_trace_from_state(state).model_dump()
        else:
            state["intake_traversal"] = None
    else:
        state["slot_being_asked"] = None
        state["slots_being_asked"] = []
        state["asked_factor"] = None
        state["asked_factors"] = []
        state["asked_bundle_condition"] = None
        state["last_asked_slots"] = []
        state["last_asked_slot"] = None
    trace.status = status  # type: ignore[assignment]
    state["agent_trace"] = trace.compact()


def _finish_insufficient(state: dict[str, Any], trace: AgentTrace, decision: RouteDecision) -> None:
    from app.services.locked_voice import insufficient_info_patient_text

    trace.status = "ok"
    trace.stop_reason = decision.question_reason
    state["draft_response"] = insufficient_info_patient_text()
    state["generator_failed"] = False
    state["question_mode"] = False
    state["question_reason"] = decision.question_reason
    state["evidence"] = []
    state["slot_being_asked"] = None
    state["slots_being_asked"] = []
    state["asked_factor"] = None
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["last_asked_slots"] = []
    state["topic_choice"] = None
    state["agent_trace"] = trace.compact()


def _store_provenance(
    state: dict[str, Any],
    trace: AgentTrace,
    *,
    named_factors: list[str],
    named_conditions: list[str],
    cited_chunk_ids: list[str],
) -> None:
    from app.services.agentic_graph_rag.provenance import _explored_factors, _observed_and_denied

    observed, denied = _observed_and_denied(
        state.get("factor_states"),
        list(state.get("matched_factors") or []),
    )
    trace.observed_factors = observed
    trace.denied_factors = denied
    trace.explored_factors = _explored_factors(trace, observed=observed, denied=denied)
    trace.named_factors = named_factors
    trace.named_conditions = named_conditions
    trace.cited_chunk_ids = cited_chunk_ids


def _parse_reply(
    obj: dict[str, Any],
) -> tuple[str | None, list[str], list[str], list[str], str | None, str]:
    if "patient_response" not in obj:
        return None, [], [], [], None, ""
    text = obj.get("patient_response")
    if not isinstance(text, str) or not text.strip():
        return None, [], [], [], None, ""
    agent_level: str | None = None
    if "triage_level" in obj:
        raw_level = obj.get("triage_level")
        if not isinstance(raw_level, str) or raw_level.strip() not in _VALID_AGENT_TRIAGE_LEVELS:
            raise _StopLoop("invalid_reply")
        agent_level = raw_level.strip()
    agent_reason = obj.get("triage_level_reason")
    if not isinstance(agent_reason, str):
        agent_reason = ""
    return (
        text.strip(),
        _str_list(obj.get("named_factors")),
        _str_list(obj.get("named_conditions")),
        _str_list(obj.get("cited_chunk_ids")),
        agent_level,
        agent_reason,
    )


def _apply_agent_triage_level(
    brief: dict[str, Any],
    trace: AgentTrace,
    *,
    agent_level: str | None,
    agent_reason: str,
) -> None:
    from app.services.disposition_brief import _max_triage_level, _triage_rank

    floor_level = str(
        brief.get("graph_minimum_triage_level") or brief.get("minimum_triage_level") or "routine_care"
    )
    if agent_level in _VALID_AGENT_TRIAGE_LEVELS:
        effective = _max_triage_level(floor_level, agent_level)
        escalated = _triage_rank(effective) > _triage_rank(floor_level)
        clamped = _triage_rank(agent_level) < _triage_rank(floor_level)
    else:
        effective = floor_level
        escalated = False
        clamped = False
    brief["minimum_triage_level"] = effective
    brief["agent_triage_level"] = agent_level
    brief["agent_triage_reason"] = agent_reason or ""
    brief["triage_escalated_by_agent"] = escalated
    brief["agent_below_floor_clamped"] = clamped
    primary = str(brief.get("primary_condition") or "").strip()
    if primary:
        trace.concluded_condition = primary
    trace.graph_minimum_triage_level = floor_level
    trace.agent_triage_level = agent_level or ""
    trace.final_triage_level = effective
    trace.triage_escalated_by_agent = escalated
    trace.agent_triage_reason = agent_reason or ""
    trace.notes.append(
        f"disposition_decision:floor={floor_level},agent={agent_level or 'default'},"
        f"final={effective},escalated={escalated},clamped={clamped}"
    )


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _empty_bayesian_payload(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "trace_id": f"bayesian-{state.get('session_id', '')}",
        "title": f"Chat turn (bayesian): {state.get('session_id', '')}",
        "matched_factors": list(state.get("matched_factors") or []),
        "candidate_conditions": [],
        "condition_risks": [],
        "nodes": [],
        "edges": [],
        "steps": [],
    }


def _write_posteriors(payload: dict[str, Any], posteriors: dict[str, float]) -> None:
    """Annotate condition_risks rows with Bayesian posteriors while preserving heuristic risk_score."""
    risks = list(payload.get("condition_risks") or [])
    seen: set[str] = set()
    updated: list[dict[str, Any]] = []
    for item in risks:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        name = str(row.get("condition") or "").strip()
        if name in posteriors:
            row["posterior"] = float(posteriors[name])
            seen.add(name)
        updated.append(row)
    for name, value in posteriors.items():
        if name in seen:
            continue
        updated.append(
            {
                "condition": name,
                "risk_score": 0.0,
                "path_count": 0,
                "posterior": float(value),
            }
        )
    payload["condition_risks"] = updated


def _build_route_brief(state: dict[str, Any]) -> dict[str, Any]:
    """Build the local disposition brief, Chroma citations, and structural graph trace.

    Invariant: ``BayesianNotConfiguredError`` propagates as a ``tool_error`` (never
    silently falling back to heuristic scoring), and Bayesian ``posteriors`` stay on
    ``graph_traversal`` / ``disposition_brief`` for Session Lab audit — never inside
    ``_brief_observation`` where the LLM could quote raw probabilities to the patient.
    """
    from app.config import _normalize_disposition_mode, settings
    from app.services.bayesian.route import get_bayesian_route, require_disposition_action
    from app.services.disposition_brief import build_disposition_brief

    mode = _normalize_disposition_mode(str(state.get("disposition_mode") or settings.disposition_mode))
    primary = None
    level = None
    posteriors = None
    inference = "deterministic"
    if mode == "bayesian":
        route = get_bayesian_route()
        raw_posteriors = dict(route.update_evidence(dict(state.get("factor_states") or {})))
        recommendation = route.recommend_disposition(raw_posteriors)
        primary = recommendation.primary_condition
        level = require_disposition_action(recommendation.action)
        posteriors = dict(recommendation.posteriors or raw_posteriors)
        inference = "bayesian"

    chunk_matches = []
    if settings.rag_load:
        from app.services.rag.chunk_retrieval import (
            chunk_matches_to_evidence,
            retrieve_rag_chunk_matches,
        )

        chunk_matches = retrieve_rag_chunk_matches(
            str(state.get("message_normalized") or state.get("message") or ""),
            state.get("encoder_pooled_embedding") or None,
            state.get("clinical_checklist") or [],
        )
        state["chunk_matches"] = [m.model_dump() for m in chunk_matches]
    else:
        state["chunk_matches"] = []

    trace = None
    if settings.graphrag_load:
        from app.services.graphrag.inference import get_condition_scorer
        from app.services.graphrag.orchestrator import attach_structural_trace

        trace = attach_structural_trace(state, scorer=get_condition_scorer("heuristic"))

    if settings.rag_load and not settings.graphrag_load:
        state["evidence"] = chunk_matches_to_evidence(chunk_matches)
    elif trace is not None or settings.rag_load:
        from app.services.rag.evidence_builder import build_generator_evidence

        state["evidence"] = build_generator_evidence(
            trace=trace,
            chunk_matches=chunk_matches if settings.rag_load else None,
        )
    else:
        state["evidence"] = []

    graph = state.get("graph_traversal")
    if inference == "bayesian":
        graph = dict(graph) if isinstance(graph, dict) else _empty_bayesian_payload(state)
        if posteriors is not None:
            _write_posteriors(graph, posteriors)
            graph["posteriors"] = posteriors
        graph["inference"] = "bayesian"
        graph["bayesian_primary_condition"] = primary
        graph["bayesian_triage_level"] = level
        state["graph_traversal"] = graph
    brief = build_disposition_brief(
        graph_traversal=graph if isinstance(graph, dict) else None,
        factor_matching_audit=state.get("factor_matching_audit")
        if isinstance(state.get("factor_matching_audit"), dict)
        else None,
        clinical_checklist=list(state.get("clinical_checklist") or []),
        candidate_conditions=list(state.get("candidate_conditions") or []),
        matched_factors=list(state.get("matched_factors") or []),
        inference_mode=inference,
        bayesian_primary=primary,
        bayesian_level=level,
    )
    if posteriors is not None:
        brief = dict(brief)
        brief["posteriors"] = posteriors
    from app.services.checklist_notes import attach_checklist_notes

    if not str(state.get("checklist_notes") or "").strip():
        attach_checklist_notes(state)
    graph_traversal = state.get("graph_traversal")
    if (
        isinstance(graph_traversal, dict)
        and graph_traversal.get("condition_traversals")
        and brief.get("primary_condition")
    ):
        graph_traversal = dict(graph_traversal)
        graph_traversal["concluded_condition"] = str(brief["primary_condition"])
        state["graph_traversal"] = graph_traversal
    state["disposition_brief"] = brief
    return brief


def _brief_observation(brief: dict[str, Any], state: dict[str, Any]) -> str:
    from app.config import settings

    lines = [
        f"primary_condition: {brief.get('primary_condition')}",
        f"minimum_triage_level: {brief.get('minimum_triage_level')}",
    ]
    graph = state.get("graph_traversal") if isinstance(state.get("graph_traversal"), dict) else {}
    paths: list[str] = []
    for row in graph.get("steps") or []:
        if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"].strip():
            paths.append(row["path"].strip())
    for line in paths[: int(settings.route_max_paths_per_result)]:
        lines.append(f"path: {line}")
    chunks = [str(item) for item in (state.get("traversed_chunk_ids") or []) if str(item).strip()]
    if chunks:
        lines.append("chunk_ids: " + ", ".join(chunks))
    text = "\n".join(lines)
    return text[: int(settings.route_max_observation_chars)]


def _fail(state: dict[str, Any], trace: AgentTrace, status: str, raw: str = "") -> dict[str, Any]:
    from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT

    trace.status = status  # type: ignore[assignment]
    trace.stop_reason = status
    if raw:
        trace.notes.append(raw[:2000])
    state["agent_trace"] = trace.compact()
    state["draft_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["generator_failed"] = True
    state["question_mode"] = False
    state["slot_being_asked"] = None
    state["slots_being_asked"] = []
    state["asked_factor"] = None
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    return state


def _model_call(
    messages: list[dict[str, str]],
    model: Model,
    trace: AgentTrace,
    started: float,
    *,
    phase: str = "commit",
) -> str:
    from app.config import settings

    if time.monotonic() - started > float(settings.route_timeout_sec):
        raise TimeoutError
    if trace.steps_taken >= int(settings.route_max_model_calls):
        raise _StopLoop("limit_reached")
    trace.steps_taken += 1
    if model is _BUILTIN_DEFAULT_MODEL:
        return _default_model(messages, phase=phase) or ""
    return model(messages) or ""


def _is_reply_prompt(messages: list[dict[str, str]]) -> bool:
    if not messages:
        return False
    last = str(messages[-1].get("content") or "")
    return last.startswith(("Write the reply JSON now.", "Rewrite the reply JSON."))


def _default_model(messages: list[dict[str, str]], *, phase: str | None = None) -> str:
    from app.services.generator import (
        DISPOSITION_MAX_NEW_TOKENS,
        generate_from_messages,
        generator_model_configured,
    )

    if not generator_model_configured():
        return ""
    resolved_phase = phase or ("reply" if _is_reply_prompt(messages) else "commit")
    if resolved_phase == "advise_reply":
        return (
            generate_from_messages(
                messages,
                max_new_tokens=DISPOSITION_MAX_NEW_TOKENS,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=_ROUTE_ADVISE_REPLY_SCHEMA,
            )
            or ""
        )
    if resolved_phase == "reply":
        return (
            generate_from_messages(
                messages,
                max_new_tokens=DISPOSITION_MAX_NEW_TOKENS,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=_ROUTE_REPLY_SCHEMA,
            )
            or ""
        )
    return (
        generate_from_messages(
            messages,
            max_new_tokens=1024,
            temperature=0.2,
            response_mime_type="application/json",
        )
        or ""
    )


_BUILTIN_DEFAULT_MODEL = _default_model


def _history(state: dict[str, Any]) -> list[dict[str, str]]:
    from app.config import settings

    rows: list[dict[str, str]] = []
    for item in state.get("messages") or []:
        if isinstance(item, dict):
            role = str(item.get("role") or "user")
            content = str(item.get("content") or "")
        else:
            role = str(getattr(item, "type", "") or "user")
            content = str(getattr(item, "content", "") or "")
        if role in {"human", "user"}:
            role = "user"
        elif role in {"ai", "assistant"}:
            role = "assistant"
        else:
            role = "user"
        text = content.strip()
        if not text:
            continue
        if rows and rows[-1]["role"] == role:
            rows[-1]["content"] = f"{rows[-1]['content']}\n{text}"
        else:
            rows.append({"role": role, "content": text})
    keep = max(1, int(settings.route_history_turns)) * 2
    return rows[-keep:]


def _history_with_opening(state: dict[str, Any], opening: str) -> list[dict[str, str]]:
    """Attach the Step 1 prompt without creating two consecutive ``user`` turns."""
    rows = _history(state)
    if rows and rows[-1]["role"] == "user":
        rows[-1] = {
            "role": "user",
            "content": f"Latest patient message:\n{rows[-1]['content']}\n\n{opening}",
        }
        return rows
    rows.append({"role": "user", "content": opening})
    return rows


def _opening_prompt(state: dict[str, Any], suggestions: list[dict[str, str]]) -> str:
    """Build the Step 1 commit/tool prompt.

    Invariant: keep the word ``reply`` out of this Step 1 prompt so offline
    eval stubs that distinguish Step 1 from Step 2 by ``"reply" in last`` stay unambiguous.
    """
    from app.config import settings
    from app.services.agentic_graph_rag.tools import INTAKE_TOOL_NAMES, render_tool_catalog
    from app.services.intake_enricher import _format_kind_label_line

    notes = str(state.get("checklist_notes") or "")[: int(settings.route_max_notes_chars)]
    slot_names = [
        item["name"]
        for item in suggestions
        if item.get("kind") == "slot" and item.get("name")
    ]
    factor_names = [
        item["name"]
        for item in suggestions
        if item.get("kind") == "factor" and item.get("name")
    ]
    coverage = state.get("coverage") if isinstance(state.get("coverage"), dict) else {}
    active_sid = str((coverage or {}).get("active_symptom_id") or "").strip()
    slot_line = ", ".join(slot_names) if slot_names else "(none)"
    factor_line = ", ".join(factor_names) if factor_names else "(none)"
    sid_hint = f" (active symptom_id={active_sid})" if active_sid else ""
    catalog = render_tool_catalog(INTAKE_TOOL_NAMES)
    kind_labels = _format_kind_label_line()
    from app.config import _normalize_disposition_mode

    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )
    early_hit = None
    if mode != "bayesian":
        from app.orchestrator.relevance_ranker import early_convergence_hit
        from app.triage_profiles import profile_from_state

        early_hit = early_convergence_hit(
            dict(state.get("factor_states") or {}),
            matched_factors=state.get("matched_factors"),
            profile=profile_from_state(state),
        )
    if early_hit is not None:
        factor_names = early_hit.specific_factors or early_hit.scoring_factors
        factors = ", ".join(factor_names)
        question_mode_guard = (
            f'Confirmed red-flag convergence for {early_hit.condition} ({factors}): '
            f'emit {{"question_mode": false}} now to proceed to triage disposition.\n'
        )
    else:
        question_mode_guard = (
            "Do not emit question_mode=false while Askable floor slots are listed, "
            "high-priority neighbourhood is open, or mechanical confirmation is open.\n"
        )
    return (
        "You are the TRI-BACK conversation agent (Step 1: tool call or commit).\n"
        'Tool call JSON: {"action": "<tool_name>", "action_input": {...}}.\n'
        "Commit JSON (emit exactly one shape when ready to commit):\n"
        '- Ask one floor slot: {"question_mode": true, "slot_being_asked": "<slot_name>"}\n'
        '- Ask 2-3 newly elicited symptom slots: {"question_mode": true, '
        '"slots_being_asked": ["<slot1>", "<slot2>"], "symptom_id": "<symptom_id>"}\n'
        '- Ask one graph factor: {"question_mode": true, "asked_factor": "<factor_name>"}\n'
        '- Ready for triage disposition: {"question_mode": false}\n'
        "Do not include patient_response in this commit step. Do not emit final_answer.\n"
        f"{question_mode_guard}"
        f"Checklist notes:\n{notes}\n"
        f"Askable floor slots{sid_hint}: {slot_line}\n"
        f"Askable graph factors: {factor_line}\n"
        f"Tools:\n{catalog}\n"
        "- update_checklist: Checklist notes already include automated extraction from the latest patient message. "
        "Call at most once per turn, only when a fact directly supported by the latest message is missing from Checklist notes "
        "(up to 3 operations). Args: operations (list of dicts):\n"
        f'  * add slot fact: {{"op": "add", "kind": "<kind>", "label": "<label>", "text": "<fact>", "reason": "<why>"}} '
        f"(allowed kind: label pairs -> {kind_labels})\n"
        '  * edit/remove own llm row: {"op": "modify"|"delete", "id": "<row_id>", ...}\n'
        '  * set factor polarity (requires span hit in latest message): {"op": "set_polarity", '
        '"factor": "<Factor>", "polarity": "affirmed"|"denied"|"unknown", "reason": "<why>"}\n'
    )
