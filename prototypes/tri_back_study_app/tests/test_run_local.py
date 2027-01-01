"""Local launcher repairs a stale Reflex .web without touching Cloud Run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_RUN_LOCAL = Path(__file__).resolve().parents[1] / "scripts" / "run_local.py"
_SPEC = importlib.util.spec_from_file_location("tri-back_run_local", _RUN_LOCAL)
assert _SPEC and _SPEC.loader
run_local = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_local)


def test_ensure_web_template_noop_when_complete(tmp_path: Path):
    template = tmp_path / "tpl"
    (template / "app").mkdir(parents=True)
    (template / "app" / "routes.js").write_text("from-template\n", encoding="utf-8")
    dest = tmp_path / ".web" / "app" / "routes.js"
    dest.parent.mkdir(parents=True)
    dest.write_text("existing\n", encoding="utf-8")
    assert run_local.ensure_web_template(tmp_path, template_dir=template) == "ok"
    assert dest.read_text(encoding="utf-8") == "existing\n"


def test_ensure_web_template_fills_missing_files(tmp_path: Path):
    template = tmp_path / "tpl"
    (template / "app").mkdir(parents=True)
    (template / "app" / "routes.js").write_text("routes\n", encoding="utf-8")
    (template / "components" / "reflex").mkdir(parents=True)
    provider = template / "components" / "reflex" / "radix_themes_color_mode_provider.js"
    provider.write_text("provider\n", encoding="utf-8")
    web_app = tmp_path / ".web" / "app"
    web_app.mkdir(parents=True)
    (web_app / "root.jsx").write_text("compiled\n", encoding="utf-8")
    assert run_local.ensure_web_template(tmp_path, template_dir=template) == "restored"
    assert (tmp_path / ".web" / "app" / "routes.js").read_text(encoding="utf-8") == "routes\n"
    assert (
        tmp_path / ".web" / "components" / "reflex" / "radix_themes_color_mode_provider.js"
    ).read_text(encoding="utf-8") == "provider\n"
    assert (web_app / "root.jsx").read_text(encoding="utf-8") == "compiled\n"


def test_ensure_web_template_leaves_absent_web_alone(tmp_path: Path):
    assert run_local.ensure_web_template(tmp_path) == "missing"
    assert not (tmp_path / ".web").exists()


def test_ensure_web_template_reinit_when_template_missing(tmp_path: Path):
    web = tmp_path / ".web"
    (web / "app").mkdir(parents=True)
    (web / "stale.txt").write_text("x", encoding="utf-8")
    missing = tmp_path / "no-such-template"
    assert run_local.ensure_web_template(tmp_path, template_dir=missing) == "reinit"
    assert not web.exists()


def test_reflex_run_args_pins_ports():
    assert run_local.reflex_run_args([]) == [
        "--frontend-port",
        "3000",
        "--backend-port",
        "8000",
    ]


def test_reflex_run_args_keeps_explicit_ports():
    extra = ["--frontend-port", "3005", "--backend-port", "8005"]
    assert run_local.reflex_run_args(extra) == extra


def test_pin_sqlite_hot_reload_exclude(tmp_path, monkeypatch):
    monkeypatch.delenv("REFLEX_HOT_RELOAD_EXCLUDE_PATHS", raising=False)
    joined = run_local.pin_sqlite_hot_reload_exclude(tmp_path)
    data = str((tmp_path / "data").resolve())
    assert (tmp_path / "data").is_dir()
    assert data in joined.split(__import__("os").pathsep)
    assert data in __import__("os").environ["REFLEX_HOT_RELOAD_EXCLUDE_PATHS"]


def test_port_is_busy_detects_bound_socket():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(1)
        assert run_local.port_is_busy(port) is True


def test_ensure_local_ports_polls_and_escalates_sigkill_on_unix(monkeypatch):
    clock = {"t": 0.0}
    kills: list[tuple[list[int], bool]] = []
    busy_calls = {"n": 0}

    def fake_port_is_busy(port: int) -> bool:
        if port != run_local.FRONTEND_PORT:
            return False
        busy_calls["n"] += 1
        # Busy initially and until after SIGKILL escalation (> 2.0s).
        return clock["t"] < 2.2

    def fake_sleep(sec: float) -> None:
        clock["t"] += sec

    def fake_kill(pids: list[int], *, force: bool = False) -> None:
        kills.append((list(pids), force))

    monkeypatch.setattr(run_local.sys, "platform", "darwin")
    monkeypatch.setattr(run_local.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(run_local.time, "sleep", fake_sleep)
    monkeypatch.setattr(run_local, "port_is_busy", fake_port_is_busy)
    monkeypatch.setattr(run_local, "pids_listening_on", lambda _p: [4242])
    monkeypatch.setattr(run_local, "kill_pids", fake_kill)

    rc = run_local.ensure_local_ports(kill_stale=True)
    assert rc == 0
    assert ([4242], False) in kills
    assert ([4242], True) in kills


def test_ensure_web_template_falls_back_to_venv_python(tmp_path: Path, monkeypatch):
    template = tmp_path / "venv_tpl"
    (template / "app").mkdir(parents=True)
    (template / "app" / "routes.js").write_text("from-venv\n", encoding="utf-8")

    web = tmp_path / ".web"
    (web / "app").mkdir(parents=True)
    (web / "app" / "root.jsx").write_text("keep-me\n", encoding="utf-8")

    fake_python = tmp_path / ".venv" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text("", encoding="utf-8")

    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "reflex_base":
            raise ImportError("no reflex_base in outer python")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(
        run_local.subprocess,
        "check_output",
        lambda cmd, **_kw: str(template) + "\n",
    )

    action = run_local.ensure_web_template(tmp_path, python=fake_python)
    assert action == "restored"
    assert (web / "app" / "root.jsx").read_text(encoding="utf-8") == "keep-me\n"
    assert (web / "app" / "routes.js").read_text(encoding="utf-8") == "from-venv\n"


def test_vendored_cytoscape_is_loaded_locally():
    app_py = (
        Path(__file__).resolve().parents[1]
        / "tri_back_study_app"
        / "tri_back_study_app.py"
    )
    src = app_py.read_text(encoding="utf-8")
    assert 'src="/cytoscape-3.30.4.min.js"' in src
    assert "unpkg.com" not in src
    vendored = Path(__file__).resolve().parents[1] / "assets" / "cytoscape-3.30.4.min.js"
    assert vendored.is_file()
    assert vendored.stat().st_size > 100_000
