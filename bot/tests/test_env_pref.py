"""TRI_BACK_* env lookup and canonical config normalization."""

from __future__ import annotations

import pytest

from app.config import (
    Settings,
    _env_bool,
    _normalize_disposition_mode,
    _normalize_generator_backend,
    _normalize_graph_inference,
    env_lookup,
)


def test_env_lookup_reads_tri_back(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRI_BACK_RAG", "0")
    assert env_lookup("TRI_BACK_RAG") == "0"
    assert _env_bool("TRI_BACK_RAG", True) is False


def test_env_lookup_unset_uses_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TRI_BACK_CHAT_RATE_LIMIT", raising=False)
    assert env_lookup("TRI_BACK_CHAT_RATE_LIMIT") is None
    assert _env_bool("TRI_BACK_LOCAL_ENCODERS", False) is False


def test_settings_defaults_local_encoders_off_and_rag_top_k_10():
    s = Settings()
    assert s.local_encoders_load is False
    assert s.rag_top_k == 10
    assert s.app_version == "0.1.6"
    assert not hasattr(s, "ner_load")
    assert not hasattr(s, "gliner_load")
    assert not hasattr(s, "sat_splitter_load")
    assert not hasattr(s, "query_classifier_load")
    assert not hasattr(s, "graph_backend")
    assert not hasattr(s, "force_factor_ask")


def test_normalizers_accept_only_canonical_values():
    assert _normalize_generator_backend("local") == "local"
    assert _normalize_generator_backend("vertex") == "vertex"
    assert _normalize_generator_backend("openai_compat") == "openai_compat"
    for bad in ("gemini", "mistral", "openai", "ollama"):
        with pytest.raises(ValueError):
            _normalize_generator_backend(bad)

    assert _normalize_disposition_mode("llm") == "llm"
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    for bad in ("deterministic", "agentic", "bn", "default"):
        with pytest.raises(ValueError):
            _normalize_disposition_mode(bad)

    assert _normalize_graph_inference("unranked") == "unranked"
    assert _normalize_graph_inference("bayesian") == "bayesian"
    with pytest.raises(ValueError):
        _normalize_graph_inference("heuristic")
