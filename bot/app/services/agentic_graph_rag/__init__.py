"""Ontology, tools, and supervised ``route`` conversation loop for TRI-BACK.

Lazy imports keep heavy dependencies (generator backends, graph client) off the
module-import path, matching ``app.services.graphrag``.
"""

from __future__ import annotations

__all__ = [
    "load_ontology",
    "get_factor_question_spec",
    "render_ontology_card",
    "run_route_turn",
    "FRAMEWORK_PATH",
]


def run_route_turn(*args, **kwargs):
    from app.services.agentic_graph_rag.route_loop import run_route_turn as _fn

    return _fn(*args, **kwargs)


def load_ontology(*args, **kwargs):
    from app.services.agentic_graph_rag.ontology import load_ontology as _fn

    return _fn(*args, **kwargs)


def get_factor_question_spec(*args, **kwargs):
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec as _fn

    return _fn(*args, **kwargs)


def render_ontology_card(*args, **kwargs):
    from app.services.agentic_graph_rag.ontology import render_ontology_card as _fn

    return _fn(*args, **kwargs)


def __getattr__(name: str):
    if name == "FRAMEWORK_PATH":
        from app.services.agentic_graph_rag.prompt_template import FRAMEWORK_PATH

        return FRAMEWORK_PATH
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
