# TRI-BACK study prototype

See **[readme.txt](readme.txt)** for full setup, prerequisites, and login details.

## Prerequisites

- **Python 3.11+**
- **Reflex first-run tools**: `unzip` available on `PATH` and network access on first init so Reflex can fetch its Node/Bun frontend toolchain.
- **macOS (python.org installer)**: run `Install Certificates.command` in `/Applications/Python 3.x/` before installing packages or launching.

## Quick start (two terminal windows)

### Terminal 1 — bot backend (`:8001`)

**macOS / Linux:**

```bash
cd bot
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

**Windows (PowerShell):**

```powershell
cd bot
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

### Terminal 2 — study UI (`:3000` / WebSocket `:8000`)

**macOS / Linux:**

```bash
cd prototypes/tri_back_study_app
source .venv/bin/activate
python3 scripts/run_local.py --kill-stale
```

**Windows (PowerShell):**

```powershell
cd prototypes/tri_back_study_app
.\.venv\Scripts\Activate.ps1
python scripts/run_local.py --kill-stale
```

Open **http://localhost:3000**. Reflex WebSocket is `:8000`; bot API is `:8001`.
