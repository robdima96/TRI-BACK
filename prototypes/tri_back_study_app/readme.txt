TRI-BACK — Study prototype UI (research)
=======================================

WHAT IT IS
----------
Reflex web app for the TRI-BACK research study. Researchers
log in here. All three experimental arms call the SAME bot
backend; only the presentation differs (Arm 1: baseline text /
Arm 2: reasoning trace / Arm 3: interactive graph panel).

Pages:  /        login
        /chat    conversation
        /admin   researcher dashboard


PREREQUISITES
-------------
- Python 3.11 or newer.
- Reflex first-run setup requires `unzip` on your PATH and network access
  on first init so Reflex can download its Node/Bun frontend toolchain.
- On macOS with the python.org installer, run `Install Certificates.command`
  inside `/Applications/Python 3.x/` before installing packages or starting
  the app.


HOW TO RUN LOCALLY
------------------
Two terminal windows. Bot first, then the study UI.

Copy .env.example to .env. Set TRI_BACK_ADMIN_PASSWORD.
In bot/.env (copied from bot/.env.example), set TRI_BACK_ALLOW_OPEN_API=1
for local chat without an API key.

Do not put the bot on 8000. Reflex WebSocket must own 8000; the bot stays on 8001.
Open http://localhost:3000 (not 3001).

First-time only (venv), then run_local.py as below:

  macOS / Linux:
    cd prototypes/tri_back_study_app
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

  Windows (PowerShell):
    cd prototypes/tri_back_study_app
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Terminal 1 — bot:

  macOS / Linux:
    cd bot
    source .venv/bin/activate
    uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

  Windows (PowerShell):
    cd bot
    .\.venv\Scripts\Activate.ps1
    uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

Wait until http://127.0.0.1:8001/ready is up (warmup can take 20-40s).
Start uvicorn from the bot/ folder (not the repo root) so reload does not
pick up study-app files.

Terminal 2 — study UI:

  macOS / Linux:
    cd prototypes/tri_back_study_app
    source .venv/bin/activate
    python3 scripts/run_local.py --kill-stale

  Windows (PowerShell):
    cd prototypes/tri_back_study_app
    .\.venv\Scripts\Activate.ps1
    python scripts/run_local.py --kill-stale

--kill-stale frees leftover Reflex processes on 3000/8000 so the WebSocket
does not jump onto 8001 (that 403's against the bot). The launcher also
restores missing .web template files.

Same launcher from repo root:

  macOS / Linux:  python3 prototypes/tri_back_study_app/scripts/run_local.py --kill-stale
  Windows:        python prototypes/tri_back_study_app/scripts/run_local.py --kill-stale

Expected ports:
  UI                 http://localhost:3000
  Reflex WebSocket   http://127.0.0.1:8000
  Bot API            http://127.0.0.1:8001

The study app creates an empty local SQLite database on first start.
Do not commit data/participant_credentials.csv or data/study_roster.csv.

Optional: .env with CHATBOT_BASE_URL=http://127.0.0.1:8001


LOGIN & ADMIN DASHBOARD
-----------------------
Admin: username `admin`, password `TRI_BACK_ADMIN_PASSWORD` (required in your
       local .env). A fresh clone starts with an empty database and no
       pre-seeded participant accounts.

Arm selector:
  On the Admin login tab, researchers can select which experimental arm to
  preview for that session:
    - Arm 1 (Low transparency)
    - Arm 2 (Medium transparency)
    - Arm 3 (High transparency)

Admin session scoping (`admin_{n}`):
  Each admin login is assigned a dedicated session ID (`admin_1`, `admin_2`,
  ...). On `/admin`, the session list and full session JSON view are scoped
  strictly to the current `admin_{n}` login (there is no arbitrary session-ID
  lookup).


RELATED
-------
- Bot backend:  ../../bot/README.md
- Session lab:  ../../Evaluation/readme.txt
