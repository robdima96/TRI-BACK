"""TRI_BACK_* env lookup and canonical config normalization."""

from __future__ import annotations

import pytest

from app.config import (
    DEFAULT_DISPOSITION_MODE,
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
    assert s.app_version == "0.1.5"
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

    assert DEFAULT_DISPOSITION_MODE == "amie_kg"
    assert Settings().disposition_mode == "amie_kg"
    assert _normalize_disposition_mode(None) == "amie_kg"
    assert _normalize_disposition_mode("amie_kg") == "amie_kg"
    assert _normalize_disposition_mode("llm") == "amie_kg"
    assert _normalize_disposition_mode("LLM") == "amie_kg"
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    assert _normalize_disposition_mode("amie_llm") == "amie_llm"
    assert _normalize_disposition_mode("AMIE_LLM") == "amie_llm"
    assert _normalize_disposition_mode("free_llm") == "free_llm"
    for bad in ("deterministic", "agentic", "bn", "default"):
        with pytest.raises(ValueError, match="legacy alias: llm -> amie_kg"):
            _normalize_disposition_mode(bad)

    assert _normalize_graph_inference("unranked") == "unranked"
    assert _normalize_graph_inference("bayesian") == "bayesian"
    with pytest.raises(ValueError):
        _normalize_graph_inference("heuristic")


def test_agent_trace_defaults_to_amie_kg_and_accepts_amie_llm():
    from app.services.amie_kg.trace_schemas import AgentTrace

    default_trace = AgentTrace()
    assert default_trace.mode == "amie_kg"
    assert default_trace.disposition_mode == "amie_kg"

    amie_llm_trace = AgentTrace(mode="amie_llm", disposition_mode="amie_llm")
    assert amie_llm_trace.mode == "amie_llm"
    assert amie_llm_trace.disposition_mode == "amie_llm"


def test_pack_paths_resolves_relative_against_repo_then_bot_root(tmp_path, monkeypatch):
    from app.services.graphrag import pack_paths

    repo_root = tmp_path / "repo"
    bot_root = repo_root / "bot"
    (repo_root / "shared").mkdir(parents=True)
    (bot_root / "local_kb").mkdir(parents=True)
    repo_file = repo_root / "shared" / "edges.csv"
    bot_file = bot_root / "local_kb" / "edges.csv"
    repo_file.write_text("a,b\n", encoding="utf-8")
    bot_file.write_text("a,b\n", encoding="utf-8")

    monkeypatch.setattr(pack_paths, "_REPO_ROOT", repo_root)
    monkeypatch.setattr(pack_paths, "_BOT_ROOT", bot_root)
    monkeypatch.setattr(pack_paths, "_BOT_ENV", bot_root / ".env")

    monkeypatch.setenv("TRI_BACK_TEST_REL_PATH", "shared/edges.csv")
    assert pack_paths.resolve_env_path("TRI_BACK_TEST_REL_PATH", tmp_path / "fb") == repo_file.resolve()

    monkeypatch.setenv("TRI_BACK_TEST_REL_PATH", "local_kb/edges.csv")
    assert pack_paths.resolve_env_path("TRI_BACK_TEST_REL_PATH", tmp_path / "fb") == bot_file.resolve()

