"""Cloud Run Caddy must proxy every Reflex backend path the browser calls."""

from pathlib import Path

_CADDYFILE = (
    Path(__file__).resolve().parents[3]
    / "bot"
    / "app"
    / "services"
    / "public_host"
    / "cloud_run"
    / "Caddyfile.study"
)

_REQUIRED_BACKEND_PATHS = (
    "/_event",
    "/_event/*",
    "/_reflex",
    "/_reflex/*",
    "/ping",
    "/_upload",
    "/_upload/*",
    "/_health",
    "/_health/*",
)


def test_caddyfile_proxies_reflex_backend_paths():
    text = _CADDYFILE.read_text(encoding="utf-8")
    matcher = next(
        line for line in text.splitlines() if line.startswith("@backend_routes path ")
    )
    tokens = matcher.split()
    missing = [path for path in _REQUIRED_BACKEND_PATHS if path not in tokens]
    assert missing == [], f"Caddyfile.study is missing backend paths: {missing}"
    assert "reverse_proxy 127.0.0.1:8000" in text
