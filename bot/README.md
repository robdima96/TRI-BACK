# TRI-BACK Bot Backend

FastAPI + LangGraph clinical triage backend powered by a lean **AMIE-KG** reasoning loop and pluggable **`DomainPack`** clinical modules.

## Architecture

- **Pluggable Clinical Packs (`app/domains/`)**: Each clinical domain registers a frozen `DomainPack` (`base.py`, `registry.py`, `low_back/pack.py`) bundling canonical HPI slots, deterministic threshold & entailment rules, banned clinical abbreviations, safety-net cues, local KG CSV/factor/inventory paths, Chroma collection names, and markdown prompts (`domains/low_back/prompts/`).
- **6-Node AMIE-KG Pipeline (`app/orchestrator/`)**:
  1. `preprocess_and_safety_node` — normalizes text, binds sticky session domain/mode/bundling settings, runs pre-LLM negation-aware hard-risk screening (`services/policy.py`), and checks dormant reopen.
  2. `analyze_and_ground_node` — **AMIE Step 1** (`services/amie_kg/analyzer.py`): single structured JSON LLM call grounding canonical HPI `chart_updates` (`kind=slot, label=slot`) and canonical KG `factor_updates` (`affirmed | denied | unknown`) with deterministic ontology, threshold, polarity, and bare-reply verification gates.
  3. `build_kg_board_node` — builds the deterministic `kg_board` (`services/amie_kg/kg_board.py`) tracking question budget, consultation phase, confirmed/denied/unknown factors, grounded `working_ddx` paths, opened/unopened condition neighborhoods, KG gaps, and open HPI slots.
  4. `reason_and_reply_node` — **AMIE Steps 2 & 3** (`services/amie_kg/reasoner.py`): KG-bounded `ask | advise` decision with deterministic safety rails, fixed pre-disposition closing prompt, optional Chroma RAG retrieval, Arm 2/3 `GraphTraversalTrace` generation, and verified patient-facing drafting (`services/wording_checks.py`).
  5. `policy_gate_node` / `dormant_reply_node` — deterministic hard-risk escalation and post-disposition dormant replies (0 LLM calls).
  6. `finalize_response_node` — appends transcript turns and audit histories persisted via atomic session JSON snapshots (`app/session_store.py`) and LangGraph SQLite checkpoints (`app/orchestrator/checkpointing.py`).
- **Bayesian Seam (`app/services/bayesian/route.py`, `app/services/graphrag/inference.py`)**: Fail-closed hook for future calibrated Bayesian inference (`TRI_BACK_DISPOSITION_MODE=bayesian`, `TRI_BACK_GRAPH_INFERENCE=bayesian`).

## Key Environment Variables (`app/config.py`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_GENERATOR_BACKEND` | `local` | Generator backend: `local`, `vertex`, or `openai_compat` |
| `TRI_BACK_GENERATOR_MODEL` | backend default | Model name (e.g. `gemini-3.5-flash-lite` on Vertex) |
| `TRI_BACK_DISPOSITION_MODE` | `llm` | Clinical reasoner mode: `llm` or `bayesian` |
| `TRI_BACK_GRAPH_INFERENCE` | `unranked` | Structural graph scorer: `unranked` or `bayesian` |
| `TRI_BACK_GRAPH_RAG` | `1` | Enable local CSV knowledge graph traversal |
| `TRI_BACK_RAG` | `1` | Enable optional Chroma + Clinical_sBERT evidence retrieval |
| `TRI_BACK_LOCAL_ENCODERS` | `0` | Enable optional advisory local encoders (GliNER, SaT splitter, miniBERT query classifier) |
| `TRI_BACK_BOT_API_KEY` | unset | Shared Bearer secret for `/api/v1/chat` and `/api/v1/rephrase` (`TRI_BACK_ALLOW_OPEN_API=1` for local dev) |
| `TRI_BACK_SESSION_STORE_DIR` | `data/sessions` | Directory for durable per-session JSON snapshots |

## Running Locally

```powershell
cd bot
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001 --reload
```

Endpoints:
- `GET /health` — liveness probe
- `GET /ready` — dependency readiness (`rag`, `checkpointer`, `generator`, `encoder`, `graph`)
- `POST /api/v1/chat` — multi-turn triage turn
- `POST /api/v1/rephrase` — one-shot rephrase of an intake assistant bubble

## Running Tests

```powershell
.\bot\.venv\Scripts\python.exe -m pytest bot/tests -q
```
