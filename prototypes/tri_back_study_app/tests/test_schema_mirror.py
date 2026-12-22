"""Study-app graph schemas stay in exact lockstep with bot/app/services/graphrag/schemas.py."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import get_args

import tri_back_study_app.graph.schemas as study_schemas

REPO_ROOT = Path(__file__).resolve().parents[3]
BOT_ROOT = REPO_ROOT / "bot"

_MODEL_NAMES = (
    "GraphNode",
    "GraphEdge",
    "GraphHighlight",
    "NodeRef",
    "EdgeRef",
    "TraversalStep",
    "FactorMention",
    "FactorMatch",
    "ConditionRisk",
    "ConditionTraversal",
    "GraphTraversalTrace",
)


def _load_bot_schemas():
    bot_str = str(BOT_ROOT)
    if bot_str not in sys.path:
        sys.path.insert(0, bot_str)
    return importlib.import_module("app.services.graphrag.schemas")


def test_schema_literals_match_bot_exactly():
    bot_schemas = _load_bot_schemas()
    assert get_args(study_schemas.GraphNodeLabel) == get_args(bot_schemas.GraphNodeLabel)
    assert get_args(study_schemas.TraversalAction) == get_args(bot_schemas.TraversalAction)
    assert "deny_factor" in get_args(study_schemas.TraversalAction)
    assert "ask_factor" not in get_args(study_schemas.TraversalAction)
    assert "graph_gap" not in get_args(study_schemas.TraversalAction)


def test_all_eleven_models_have_identical_fields():
    bot_schemas = _load_bot_schemas()
    assert len(_MODEL_NAMES) == 11
    for name in _MODEL_NAMES:
        study_cls = getattr(study_schemas, name)
        bot_cls = getattr(bot_schemas, name)
        assert list(study_cls.model_fields.keys()) == list(bot_cls.model_fields.keys()), (
            f"Field mismatch on {name}: "
            f"study={list(study_cls.model_fields.keys())} vs bot={list(bot_cls.model_fields.keys())}"
        )
