# TRI-BACK Bot Backend (`v0.1.5`)

FastAPI + LangGraph clinical triage backend powered by a lean **AMIE-KG** reasoning loop and pluggable **`DomainPack`** clinical modules.

## Architecture

- **Pluggable Clinical Packs (`app/domains/`)**: Each clinical domain registers a frozen `DomainPack` (`base.py`, `registry.py`, `low_back/pack.py`) bundling canonical HPI slots, deterministic threshold & entailment rules, banned clinical abbreviations, safety-net cues, local KG CSV/factor/inventory paths, Chroma collection names, and markdown prompts (`domains/low_back/prompts/`).
- **6-Node AMIE-KG Pipeline (`app/orchestrator/`)**:
  1. `preprocess_and_safety_node` — normalizes text, binds sticky session domain/mode/bundling settings, runs pre-LLM negation-aware hard-risk screening (`services/policy.py`), and checks dormant reopen.
  2. `analyze_and_ground_node` — **AMIE Step 1** (`services/amie_kg/analyzer.py`): single structured JSON LLM call grounding canonical HPI `chart_updates` (`kind=slot, label=slot`) and canonical KG `factor_updates` (`affirmed | denied | unknown`) with deterministic ontology, threshold, polarity, and bare-reply verification gates.
  3. `build_kg_board_node` — builds the deterministic `kg_board` (`services/amie_kg/kg_board.py`) tracking question budget, consultation phase, confirmed/denied/unknown factors, grounded `working_ddx` paths, opened/unopened condition neighborhoods, KG gaps, and open HPI slots.
  4. `reason_and_reply_node` — **AMIE Steps 2 & 3** (`services/amie_kg/reasoner.py`, `services/amie_critique.py`): Step 2 Formulate & Decide over full dialogue history + `kg_board` (`ask | advise` decision + initial `draft_response`) with deterministic safety rails, stale-draft discard on rail mutation, fixed pre-disposition closing prompt, optional Chroma RAG retrieval, and Arm 2/3 `GraphTraversalTrace` generation; Step 3 **Critique & Refine** (`AMIE_CRITIQUE_SCHEMA`, adding `cited_chunk_ids` on RAG advise turns) with KG provenance and wording verification/repair (`services/clinical_rails.py`, `services/wording_checks.py`).
  5. `policy_gate_node` / `dormant_reply_node` — deterministic hard-risk escalation and post-disposition dormant replies (0 LLM calls).
  6. `finalize_response_node` — appends transcript turns and audit histories persisted via atomic session JSON snapshots (`app/session_store.py`) and LangGraph SQLite checkpoints (`app/orchestrator/checkpointing.py`).
- **Harmonized 3-Tier Modes & Shared Rails (`app/services/clinical_rails.py`, `app/services/amie_critique.py`)**: All three reasoning harnesses (`free_llm`, `amie_llm`, `amie_kg`) share `system_instruction.md`, pre-LLM `RISK_CATALOG` hard-risk gating, `amie_kg/llm_adapter.py`, full dialogue history (`orchestrator/messages.py`; `amie_kg` Step 1 uses recent turns + chart), and shared safety/wording rails (`clinical_rails.py`: triage-floor clamp, closing prompt, wording verification/repair). `amie_llm` (`services/amie_llm.py`) and `amie_kg` share the symmetric 3-step loop (3 LLM calls/turn) and Step 3 Critique & Refine (`amie_critique.py`), while `free_llm` (`services/free_llm.py`) runs a single-call inline CoT.
- **Bayesian Seam (`app/services/bayesian/route.py`, `app/services/graphrag/inference.py`)**: Fail-closed hook for future calibrated Bayesian inference (`TRI_BACK_DISPOSITION_MODE=bayesian`, `TRI_BACK_GRAPH_INFERENCE=bayesian`).

## Setup & Prerequisites

Requires **Python 3.11+**. Copy [`bot/.env.example`](.env.example) to `bot/.env` and configure your generator backend before starting the server.

Choose the install extra that matches your workflow:

- `pip install -e ".[generator-api]"` — lean install for Vertex AI (`google-genai`) or OpenAI-compatible HTTP backends without pulling PyTorch/transformers.
- `pip install -e ".[dev]"` — comprehensive local development install (includes `pytest`, `ruff`, `mypy`, `generator-api`, local encoders, Chroma RAG, local LLM, and PDF extras).

**macOS / Linux:**

```bash
cd bot
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[generator-api]"   # or ".[dev]" for tests and local models
cp .env.example .env
```

**Windows (PowerShell):**

```powershell
cd bot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[generator-api]"   # or ".[dev]" for tests and local models
Copy-Item .env.example .env
```

### Vertex AI Authentication (Local ADC Warning)

When using `TRI_BACK_GENERATOR_BACKEND=vertex` locally, authenticate with user Application Default Credentials via the Google Cloud CLI:

```bash
gcloud auth application-default login
```

> **Warning — `GOOGLE_APPLICATION_CREDENTIALS` conflict:** Locally (outside Cloud Run), `app/services/vertex_auth.py` **rejects** `GOOGLE_APPLICATION_CREDENTIALS` if it is set in the bot's shell environment and reports Vertex as not ready on `GET /ready`. Unset `GOOGLE_APPLICATION_CREDENTIALS` in the terminal running `uvicorn` (`unset GOOGLE_APPLICATION_CREDENTIALS` on macOS/Linux, or `Remove-Item Env:GOOGLE_APPLICATION_CREDENTIALS` in PowerShell) so user ADC is used instead.

### Decoding & Vertex Temperature Notes

- **`TRI_BACK_VERTEX_SEND_TEMPERATURE`** defaults to `0` (`False`): on the Vertex publisher path, `temperature` is omitted by default per Gemini 3.x vendor guidance.
- Setting `TRI_BACK_VERTEX_SEND_TEMPERATURE=1` passes `TRI_BACK_GENERATOR_TEMPERATURE` (if set) or the call-site temperature (`0.1` / `0.2`) to Vertex.
- **`TRI_BACK_GENERATOR_TEMPERATURE`** (unset by default) applies an optional uniform float temperature override across backends (passed directly on `local` and `openai_compat`, and on `vertex` only when `TRI_BACK_VERTEX_SEND_TEMPERATURE=1`).

## Reasoning Modes vs Study UI Arms

- **Backend reasoning modes (`TRI_BACK_DISPOSITION_MODE`)** control the clinical inference pipeline:
  - `amie_kg` (default; legacy alias `llm`) — 3-step AMIE-KG loop grounded on the local v6 knowledge graph.
  - `amie_llm` — symmetric 3-step AMIE loop without the KG or HPI board.
  - `free_llm` — single-call KG-free LLM baseline.
  - `bayesian` — fail-closed seam for future calibrated Bayesian inference.
- **Study UI Arms (`1` / `2` / `3`)** in [`prototypes/tri_back_study_app/`](../prototypes/tri_back_study_app/) are frontend presentation layers only (Arm 1 = Low transparency / plain text, Arm 2 = Medium transparency / reasoning trace, Arm 3 = High transparency / interactive knowledge graph). All three arms call the **same** bot backend.
- **Running KG-free modes on a fresh clone**: the clinical `Knowledge Base/` CSV pack is excluded from public Git. On a fresh clone without those CSVs, you can still run the bot end-to-end by setting `TRI_BACK_DISPOSITION_MODE=free_llm` (or `amie_llm`) together with `TRI_BACK_GRAPH_RAG=0` and `TRI_BACK_RAG=0` in `bot/.env`.

## Environment Variables (`app/config.py`)

### Generator & Decoding

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_GENERATOR_BACKEND` | `local` | Generator backend: `local`, `vertex`, or `openai_compat` |
| `TRI_BACK_GENERATOR_MODEL` | backend default | Model name (`gemini-3.5-flash-lite` on Vertex, `mistral-local` on local) |
| `TRI_BACK_VERTEX_PROJECT_ID` | unset | GCP project ID for Vertex AI |
| `TRI_BACK_VERTEX_LOCATION` | `us` | Vertex AI location/region |
| `TRI_BACK_THINKING_LEVEL` | `MINIMAL` | Vertex Gemini thinking level: `MINIMAL`, `LOW`, `MEDIUM`, or `HIGH` |
| `TRI_BACK_VERTEX_SEND_TEMPERATURE` | `0` | Pass `temperature` to Vertex (`0` omits it per Gemini 3.x guidance) |
| `TRI_BACK_GENERATOR_TEMPERATURE` | unset | Optional uniform temperature override across backends |
| `TRI_BACK_GENERATOR_SEED` | unset | Optional integer decoding seed (applied on backends that support it) |
| `TRI_BACK_OPENAI_BASE_URL` | unset | Base URL for `openai_compat` chat-completions endpoint |
| `TRI_BACK_OPENAI_API_KEY` | unset | Bearer API key for `openai_compat` (when `TRI_BACK_OPENAI_AUTH=api_key`) |
| `TRI_BACK_OPENAI_AUTH` | `api_key` | Auth mode for `openai_compat`: `api_key` or `adc` |
| `TRI_BACK_OPENAI_TIMEOUT_SEC` | `300.0` | HTTP request timeout (seconds) for `openai_compat` |
| `TRI_BACK_OPENAI_STRICT_SCHEMA` | `1` | Request strict JSON schema formatting on `openai_compat` |
| `TRI_BACK_OPENAI_ENABLE_THINKING` | unset | Optional boolean (`0`/`1`) to toggle thinking on `openai_compat` models |

### Reasoning, Retrieval, & Knowledge Graph (v6)

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_DISPOSITION_MODE` | `amie_kg` | Clinical reasoner mode: `amie_kg` (legacy alias: `llm`), `bayesian`, `amie_llm`, or `free_llm` |
| `TRI_BACK_GRAPH_INFERENCE` | `unranked` | Structural graph scorer: `unranked` or `bayesian` |
| `TRI_BACK_GRAPH_RAG` | `1` | Enable local CSV knowledge graph traversal |
| `TRI_BACK_RAG` | `1` | Enable optional Chroma + Clinical_sBERT evidence retrieval (`0` for lean runs) |
| `TRI_BACK_LOCAL_ENCODERS` | `0` | Enable optional advisory local encoders (GliNER, SaT splitter, miniBERT query classifier) |
| `TRI_BACK_GRAPH_CSV` | `Knowledge Base/.../red_flags_edges_v6_2026.12.25.csv` | Path override for the v6 clinical knowledge-graph edges CSV |
| `TRI_BACK_GRAPH_FACTORS` | `Knowledge Base/.../red_flags_factors_v6_2026.12.25.csv` | Path override for the v6 askable factors CSV |
| `TRI_BACK_GRAPH_INVENTORY` | `Knowledge Base/.../red_flags_inventory_v6_2026.12.25.json` | Path override for the v6 graph inventory JSON |
| `TRI_BACK_MAX_QUESTIONS` | `10` | Maximum intake questions per session before best-effort disposition |
| `TRI_BACK_BUNDLE_RED_FLAG_NEIGHBOURHOODS` | `1` | Bundle newly opened red-flag condition neighbourhoods (`0` for single-factor turns) |
| `TRI_BACK_ROUTE_MAX_REPAIR_CALLS` | `1` | Maximum Step 3 wording-repair retries |
| `TRI_BACK_ROUTE_MAX_REPLY_CHARS` | `1200` | Maximum character budget for drafted responses |

### Validation Ablation Toggles

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_TRIAGE_FLOOR_CLAMP` | `1` | Clamp agent disposition up to the deterministic KG/condition minimum triage floor |
| `TRI_BACK_CLOSING_PROMPT` | `1` | Ask the fixed pre-disposition closing question before advising |
| `TRI_BACK_KG_BOARD_SORT` | `heuristic` | KG board candidate ordering: `heuristic` or `alphabetical` |

### Auth, Rate Limits, & Persistence

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_BOT_API_KEY` | unset | Shared Bearer secret for `/api/v1/chat` and `/api/v1/rephrase` |
| `TRI_BACK_ALLOW_OPEN_API` | `0` | Allow unauthenticated requests when `TRI_BACK_BOT_API_KEY` is unset (local dev/tests only) |
| `TRI_BACK_CHAT_RATE_LIMIT` | `60` | Per-session sliding-window limit on chat/rephrase (`0` disables; client IP window is 3×) |
| `TRI_BACK_CHAT_RATE_WINDOW_SEC` | `60` | Sliding-window duration in seconds |
| `TRI_BACK_SESSION_STORE_DIR` | `data/sessions` | Directory for durable per-session JSON snapshots |
| `TRI_BACK_CHECKPOINT_SQLITE` | `data/langgraph_checkpoints.sqlite` | SQLite path for LangGraph checkpoints |

## Running Locally

Start `uvicorn` from the `bot/` directory so `--reload` does not watch study-app files.

**macOS / Linux:**

```bash
cd bot
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

**Windows (PowerShell):**

```powershell
cd bot
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001 --reload
```

### Endpoints

- `GET /health` — liveness probe
- `GET /ready` — dependency readiness (`rag`, `checkpointer`, `generator`, `encoder`, `graph`)
- `GET /meta` — reproducible bot provenance (`app_version`, `domain_pack_id`, `graph_version`, generator metadata, prompt & KG SHA-256 digests, and active config toggles)
- `POST /api/v1/chat` — multi-turn triage turn
- `POST /api/v1/rephrase` — one-shot rephrase of an intake assistant bubble

## Running Tests

**macOS / Linux:**

```bash
./bot/.venv/bin/python -m pytest bot/tests -q
```

**Windows (PowerShell):**

```powershell
.\bot\.venv\Scripts\python.exe -m pytest bot/tests -q
```
