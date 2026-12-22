"""Pydantic models for GraphRAG traversal traces (Graphs/app compatible)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas import ChecklistItemDump

GraphNodeLabel = Literal["Factor", "Condition", "Chunk"]
TraversalAction = Literal[
    "checklist_item",
    "match_factor",
    "match_chunk",
    "unmatched",
    "traverse_direct",
    "traverse_mediated",
    "evidence_link",
    "aggregate_conditions",
    "deny_factor",
]


class GraphNode(BaseModel):
    """Cytoscape-ready node (matches Graphs/app ``graphApi.nodeToJson``)."""

    id: str
    elementId: str
    label: GraphNodeLabel
    name: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Cytoscape-ready edge (matches Graphs/app ``graphApi.relToJson``)."""

    id: str
    elementId: str
    type: str
    source: str
    target: str
    sourceElementId: str
    targetElementId: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphHighlight(BaseModel):
    """Ordered highlight sets for Graphs/app traversal visualization."""

    node_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)


class NodeRef(BaseModel):
    label: GraphNodeLabel
    name: str
    elementId: str | None = None
    id: str | None = None


class EdgeRef(BaseModel):
    type: str
    source: NodeRef
    target: NodeRef
    elementId: str | None = None
    id: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class TraversalStep(BaseModel):
    """One auditable step in the orchestrated graph walk."""

    step: int
    action: TraversalAction
    checklist_item: ChecklistItemDump | None = None
    factor: str | None = None
    condition: str | None = None
    mediator: str | None = None
    relationship: str | None = None
    path_type: str | None = None
    chunk_id: str | None = None
    match_method: str | None = None
    match_score: float | None = None
    node_refs: list[NodeRef] = Field(default_factory=list)
    edge_refs: list[EdgeRef] = Field(default_factory=list)
    note: str | None = None


class FactorMention(BaseModel):
    """One factor mention inside a checklist item (span-scoped polarity)."""

    factor_name: str
    polarity: Literal["affirmed", "denied"]
    match_method: str = "regex"
    match_score: float = 0.0


class FactorMatch(BaseModel):
    checklist_item: ChecklistItemDump
    factor_name: str | None = None
    match_method: str = "none"
    match_score: float = 0.0
    # denied matches keep factor_name so the LLM matcher cannot re-affirm them.
    polarity: Literal["affirmed", "denied"] | None = None
    # Additional factors mentioned in the same item (mixed affirm + deny).
    mentions: list[FactorMention] = Field(default_factory=list)


class ConditionRisk(BaseModel):
    condition: str
    risk_score: float = Field(ge=0.0)
    path_count: int = Field(ge=0, default=0)
    # Bayesian posterior in [0, 1]. Heuristic and agentic traces leave this null.
    posterior: float | None = Field(default=None, ge=0.0, le=1.0)


class ConditionTraversal(BaseModel):
    """Per-condition path steps, risk score, and subgraph slice."""

    condition: str
    risk_score: float = Field(ge=0.0)
    rank: int = Field(ge=1, default=1)
    path_count: int = Field(ge=0, default=0)
    supporting_factors: list[str] = Field(default_factory=list)
    # Unique affirmed factors on scoring edges, and the subset with is_specific.
    scoring_factors: list[str] = Field(default_factory=list)
    specific_factors: list[str] = Field(default_factory=list)
    steps: list[TraversalStep] = Field(default_factory=list)
    highlight: GraphHighlight = Field(default_factory=GraphHighlight)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class GraphTraversalTrace(BaseModel):
    """Full traversal artifact for Graphs/app UI consumption."""

    trace_id: str
    mode: str = "traversal"
    title: str = ""
    # ``agentic`` means visit order, not a heuristic rank. Empty on older traces.
    inference: str = ""
    graph_version: str = ""
    checklist_items: list[ChecklistItemDump] = Field(default_factory=list)
    matched_factors: list[str] = Field(default_factory=list)
    unmatched_items: list[ChecklistItemDump] = Field(default_factory=list)
    candidate_conditions: list[str] = Field(default_factory=list)
    # The condition the disposition agent concluded. Empty when the trace is
    # a walk or a heuristic rank rather than that conclusion.
    concluded_condition: str = ""
    condition_risks: list[ConditionRisk] = Field(default_factory=list)
    condition_traversals: list[ConditionTraversal] = Field(default_factory=list)
    shared_steps: list[TraversalStep] = Field(default_factory=list)
    steps: list[TraversalStep] = Field(default_factory=list)
    highlight: GraphHighlight = Field(default_factory=GraphHighlight)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
