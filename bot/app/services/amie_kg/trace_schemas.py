"""Auditable trace models for the AMIE-KG clinical reasoning turn."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Structured decision/action recorded on a reasoning step."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class GraphHop(BaseModel):
    """One condition-neighborhood move recorded over the knowledge graph."""

    step: int
    thought: str | None = None
    action: str = ""
    from_factors: list[str] = Field(default_factory=list)
    to_conditions: list[str] = Field(default_factory=list)
    present_factors: list[str] = Field(default_factory=list)


class AgentStep(BaseModel):
    """One reasoning step: model thought, structured action, raw output, and status."""

    step: int
    thought: str | None = None
    action: ToolCall | None = None
    # Raw model text for this step (audit / debugging).
    raw: str | None = None
    status: str | None = None


class AgentTrace(BaseModel):
    """Full auditable record of an AMIE-KG reasoning turn."""

    mode: Literal["amie_kg", "route", "agentic", "amie_llm", "free_llm"] = "amie_kg"
    status: Literal[
        "ok",
        "fallback",
        "error",
        "invalid_commit",
        "invalid_reply",
        "tool_error",
        "timeout",
        "wording_failed",
        "recovered_after_repair",
        "limit_reached",
    ] = "ok"
    stop_reason: str = ""
    disposition_mode: str = "amie_kg"
    max_steps: int = 0
    steps_taken: int = 0
    steps: list[AgentStep] = Field(default_factory=list)
    # Union of provenance touched across the whole run.
    used_factors: list[str] = Field(default_factory=list)
    used_conditions: list[str] = Field(default_factory=list)
    used_chunk_ids: list[str] = Field(default_factory=list)
    # Neighborhood hops over the graph (not a disposition ranking).
    graph_trajectory: list[GraphHop] = Field(default_factory=list)
    # Unranked ontology membership hits captured at run start (orientation only).
    touched_conditions: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    observed_factors: list[str] = Field(default_factory=list)
    denied_factors: list[str] = Field(default_factory=list)
    explored_factors: list[str] = Field(default_factory=list)
    named_factors: list[str] = Field(default_factory=list)
    named_conditions: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    # Exact ontology condition named in the final JSON. Empty if omitted.
    concluded_condition: str = ""
    graph_minimum_triage_level: str = ""
    agent_triage_level: str = ""
    final_triage_level: str = ""
    triage_escalated_by_agent: bool = False
    agent_below_floor_clamped: bool = False
    agent_triage_reason: str = ""
    # Out-of-ontology condition/factor names proposed across attempts.
    out_of_ontology_events: list[dict[str, Any]] = Field(default_factory=list)
