"""Offline unit tests for patient-agent Vertex model resolution."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PATIENT_ROOT = Path(__file__).resolve().parents[1] / "patient_agent"
if not (PATIENT_ROOT / "lib" / "patient.py").is_file():
    pytest.skip(
        "Evaluation/patient_agent/lib/patient.py is absent (public clone)",
        allow_module_level=True,
    )
if str(PATIENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PATIENT_ROOT))

from lib import vertex_config  # noqa: E402
from lib.patient import VertexBackend, make_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_vertex_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local bot/.env or patient_agent/.env files from leaking into unit tests."""
    monkeypatch.setattr(vertex_config, "_ENV_LOADED", True)
    monkeypatch.delenv("PATIENT_VERTEX_MODEL", raising=False)
    monkeypatch.delenv("TRI_BACK_GENERATOR_MODEL", raising=False)
    monkeypatch.delenv("TRI_BACK_VERTEX_PROJECT_ID", raising=False)
    monkeypatch.delenv("TRI_BACK_VERTEX_LOCATION", raising=False)


@pytest.mark.parametrize(
    "bot_generator_model",
    [
        "google/medgemma-27b-text-it",
        "medgemma-2-vertex-endpoint",
        "vllm/medgemma-4b-it",
        "gemini-2.5-pro",
    ],
)
def test_default_ignores_tri_back_generator_model(
    monkeypatch: pytest.MonkeyPatch, bot_generator_model: str
) -> None:
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", bot_generator_model)

    model, source = vertex_config.resolve_vertex_model()
    assert model == "gemini-3.5-flash-lite"
    assert model == vertex_config.DEFAULT_VERTEX_MODEL
    assert source == "default"


def test_patient_vertex_model_overrides_default_and_ignores_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "google/medgemma-27b-text-it")
    monkeypatch.setenv("PATIENT_VERTEX_MODEL", "  gemini-2.5-flash-lite  ")

    model, source = vertex_config.resolve_vertex_model()
    assert model == "gemini-2.5-flash-lite"
    assert source == "PATIENT_VERTEX_MODEL"


def test_cli_model_overrides_patient_vertex_model_and_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "google/medgemma-27b-text-it")
    monkeypatch.setenv("PATIENT_VERTEX_MODEL", "gemini-2.5-flash-lite")

    model, source = vertex_config.resolve_vertex_model("  gemini-2.5-flash  ")
    assert model == "gemini-2.5-flash"
    assert source == "cli --model"


@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n "])
def test_blank_patient_vertex_model_falls_back_to_default_not_generator(
    monkeypatch: pytest.MonkeyPatch, blank_value: str
) -> None:
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "vllm/medgemma-2")
    monkeypatch.setenv("PATIENT_VERTEX_MODEL", blank_value)

    model, source = vertex_config.resolve_vertex_model(None)
    assert model == vertex_config.DEFAULT_VERTEX_MODEL
    assert source == "default"


def test_blank_cli_model_falls_through_to_patient_or_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "vllm/medgemma-2")

    model, source = vertex_config.resolve_vertex_model("   ")
    assert model == vertex_config.DEFAULT_VERTEX_MODEL
    assert source == "default"

    monkeypatch.setenv("PATIENT_VERTEX_MODEL", "gemini-patient-custom")
    model, source = vertex_config.resolve_vertex_model("   ")
    assert model == "gemini-patient-custom"
    assert source == "PATIENT_VERTEX_MODEL"


def test_vertex_runtime_keeps_project_and_location_fallback_while_decoupling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRI_BACK_VERTEX_PROJECT_ID", "demo-gcp-project")
    monkeypatch.setenv("TRI_BACK_VERTEX_LOCATION", "us-central1")
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "google/medgemma-27b-text-it")

    runtime = vertex_config.vertex_runtime()
    assert runtime.project_id == "demo-gcp-project"
    assert runtime.location == "us-central1"
    assert runtime.model == "gemini-3.5-flash-lite"
    assert runtime.model_source == "default"

    monkeypatch.delenv("TRI_BACK_VERTEX_LOCATION", raising=False)
    runtime_default_loc = vertex_config.vertex_runtime()
    assert runtime_default_loc.location == vertex_config.DEFAULT_VERTEX_LOCATION
    assert runtime_default_loc.model == "gemini-3.5-flash-lite"


def test_vertex_backend_uses_decoupled_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRI_BACK_VERTEX_PROJECT_ID", "demo-gcp-project")
    monkeypatch.setenv("TRI_BACK_GENERATOR_MODEL", "google/medgemma-27b-text-it")

    backend = make_backend("vertex", {})
    assert isinstance(backend, VertexBackend)
    assert backend.model == "gemini-3.5-flash-lite"
    assert backend.runtime.model_source == "default"
    assert backend.runtime.project_id == "demo-gcp-project"
