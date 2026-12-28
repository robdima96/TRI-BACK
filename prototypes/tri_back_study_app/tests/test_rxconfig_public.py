"""Public Reflex config uses the page origin, not a baked Cloud Run hostname."""

import os
from pathlib import Path

from reflex_base.constants.state import StateManagerMode

from rxconfig import exclude_sqlite_from_hot_reload, public_reflex_settings


def test_local_pins_ports_and_does_not_set_api_url():
    settings = public_reflex_settings(public=False)
    assert settings["frontend_port"] == 3000
    assert settings["backend_port"] == 8000
    assert settings["state_manager_mode"] == StateManagerMode.MEMORY
    assert "api_url" not in settings
    assert "deploy_url" not in settings


def test_public_is_same_origin():
    settings = public_reflex_settings(public=True)
    assert "api_url" not in settings
    assert "deploy_url" not in settings
    assert settings["backend_port"] == 8000
    assert "frontend_port" not in settings
    assert settings["cors_allowed_origins"] == ["*"]
    assert "state_manager_mode" not in settings


def test_local_excludes_sqlite_data_from_hot_reload(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("REFLEX_HOT_RELOAD_EXCLUDE_PATHS", raising=False)
    joined = exclude_sqlite_from_hot_reload(tmp_path)
    data = str((tmp_path / "data").resolve())
    assert (tmp_path / "data").is_dir()
    assert data in joined.split(os.pathsep)
