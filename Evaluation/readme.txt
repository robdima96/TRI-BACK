TRI-BACK — Session Lab and evaluation runs
==========================================

WHAT IT IS
----------
A local FastAPI app for developers and researchers. It does not talk to study
participants. Session Lab reads bot session JSON files from
`../bot/data/sessions`.

Three views, switched from the top navigation bar on every page:

- Sessions (`/`): Lists bot session JSON from `../bot/data/sessions`. Open a
  row for the transcript, turn-audit hover detail, clinical checklist,
  orchestrator trace, disposition, factor audit, and raw payloads.
- Manual chat (`/chat`): Posts each message to the bot (`POST /api/v1/chat`)
  with your chosen disposition mode and shows the saved session with the same
  hover detail. Those sessions also appear in the Sessions list.
- Evaluation runs (`/runs`): Runs OSCE cards through the simulated patient
  agent, keeps one bot log per case, and renders it as all three study arms
  (Low / Medium / High transparency).

The patient agent lives in `patient_agent/` inside this folder and stays off
Git. If it is not present on the machine, Sessions and Manual chat still work
and the Evaluation runs pages indicate that the patient agent is unavailable.


EVALUATION RUNS (`/runs`) VS RUN METRICS (`/runs/{id}/metrics`)
---------------------------------------------------------------
- `/runs` (Evaluation runs index & defaults):
  - Lists past runs with mode filter pills (`AMIE-KG`, `AMIE LLM`, `Free LLM`,
    and `Bayesian` when present) and search.
  - Launches either the validated suite or a new custom run (`/runs/new`).
  - Holds the collapsible "Default patient simulator prompt & knobs" drawer
    (`POST /knobs`), where you save defaults for future automated runs and
    select the **Bot disposition mode** (`amie_kg` / `amie_llm` / `free_llm` /
    `bayesian`) used by both automated runs and manual chat.

- `/runs/{id}/metrics` (Suite statistics, provenance & exports):
  - Displays overall contingency tables, condition and disposition accuracy /
    F1 / under-triage / over-triage diagnostics, per-case outcomes, and direct
    links to the saved session and Low / Medium / High arm renders.
  - Displays decoding & bot provenance captured from the bot's `GET /meta`
    endpoint (model, backend, graph version, prompt & KG SHA-256 digests,
    active ablation toggles, and frozen gold-CSV SHA-256 snapshot).
  - Provides downloadable **Export CSV** (`/runs/{id}/export.csv`) and
    **Export JSON** (`/runs/{id}/export.json`) buttons.
  - Includes per-run simulator controls (re-run with edited settings) and OSCE
    card upload.

IMPORTANT — Patient simulator prompt vs bot system prompt:
  The editable prompt in Session Lab is the **patient simulator prompt** sent
  to the simulated patient LLM. It does NOT edit the TRI-BACK bot's clinical
  system prompt (which lives in `bot/app/domains/low_back/prompts/`). Patient
  simulator settings apply only to automated runs; **Bot disposition mode**
  applies to both automated runs and manual chat.


HOW TO RUN LOCALLY
------------------
Requires Python 3.11+. Start the bot on http://127.0.0.1:8001 if you want live
chat or live evaluation runs.

Chat calls use the same credential as the study app. Copy `.env.example` to
`.env` and set `TRI_BACK_BOT_API_KEY` to the same value as the bot (or leave
empty when the local bot runs with `TRI_BACK_ALLOW_OPEN_API=1`). `.env` is
gitignored; restart Session Lab after changing it. Requests send
`Authorization: Bearer`, plus a Cloud Run identity header when `TRI_BACK_BOT_URL`
is a hosted `https://` address.

`TRI_BACK_BOT_URL` in `.env` overrides the bot URL saved with a run. Vertex
settings in `Evaluation/.env` override `bot/.env`. A relative
`GOOGLE_APPLICATION_CREDENTIALS` path is resolved from `Evaluation/`.

Manual terminal setup (macOS / Linux):

  cd Evaluation
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  uvicorn app:app --host 127.0.0.1 --port 8765

Manual terminal setup (Windows PowerShell):

  cd Evaluation
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  uvicorn app:app --host 127.0.0.1 --port 8765

Quick launcher:
  Double-click `start.bat` (Windows) or `start.command` (macOS). The launcher
  creates `.venv`, installs `requirements.txt` when it changes, and opens the
  browser. Bot calls use `httpx`, so the python.org macOS installer works with
  hosted HTTPS bots after running `Install Certificates.command`.

macOS permissions & Sequoia Gatekeeper notes:
  - If `start.command` is not executable after cloning/unzipping, run:
      chmod +x start.command
  - On macOS Sequoia (or newer), Gatekeeper may block double-clicking
    `start.command` from a downloaded archive. Either open **System Settings ->
    Privacy & Security** and click **Open Anyway**, or remove the quarantine
    attribute from Terminal inside `Evaluation/`:
      xattr -dr com.apple.quarantine .

Open:  http://127.0.0.1:8765

Relative card paths (default `cards`) are read from `Evaluation/`.
Derived transcripts are written under `Evaluation/outputs/` and are not
committed. The bot does not take a temperature setting from Session Lab.


RELATED
-------
- Bot backend:   ../bot/README.md
- Study UI:      ../prototypes/tri_back_study_app/readme.txt
