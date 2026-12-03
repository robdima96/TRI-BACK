# Unified `route` Conversation Architecture

**Constitution:** Local clinical safety, ontology grounding, coverage gates, disposition brief construction, wording verification, and session audit stay in deterministic Python code. One unified conversation loop (`route`) handles both intake questioning and triage advice.

---

## 1. Turn Pipeline (`bot/app/orchestrator/graph.py`)

Every chat turn executes through an 8-node LangGraph state machine (`build_chat_graph`):

1. `preprocess_input` — normalizes the latest user message and clears transient per-turn fields (`wording_check`, `checklist_notes`, `utterance_analysis`, `patient_question_brief`).
2. `ingest_input` — stamps sticky session configuration on turn 1 (`triage_profile`, `disposition_mode`, and seeded profile chief complaint).
3. `encode_input` — runs negation-gated regex extractors, word-bounded `RISK_CATALOG` checks, optional zero-shot `GliNER-BioMed` span NER, `Clinical_sBERT` query embeddings, dormancy symptom-change detection, and one `SaT` + `miniBERT` utterance-analysis pass.
4. Conditional post-encode routing (`_route_after_encode`):
   - Non-empty `risk_hits` short-circuit directly to `policy_gate`.
   - Dormant sessions without `symptoms_changed` route to `dormant_reply`.
   - Active intake turns continue to `enrich_checklist`.
5. `enrich_checklist` — credits volunteered floor slots, runs a single LLM checklist-enrichment pass (`propose_checklist_enrichment`, or standalone `answer_patient_question` on question-only turns), updates deterministic sticky `factor_states` (`factor_matcher.py`), and appends `extraction_history`.
6. `evaluate_coverage` — consolidates symptom instances to one chief complaint, evaluates HPI floor coverage once, identifies any newly elicited chief complaint (`newly_elicited_symptom_id`), and builds `checklist_notes`.
7. `route_conversation` — runs `run_route_turn` (`bot/app/services/agentic_graph_rag/route_loop.py`): optional graph/chart tool steps, supervised JSON commit (`supervise_commit`), and grounded JSON reply with wording checks.
8. `policy_gate` -> `finalize_response` — applies hard-risk overrides and generator-failure retry rules, transitions completed sessions to `dormant`, emits the `AIMessage`, and filters participant-facing graph fields.

---

## 2. Disposition Modes (`TRI_BACK_DISPOSITION_MODE`)

Conversation control is always `route`. `TRI_BACK_DISPOSITION_MODE` selects the clinical reasoning engine inside `route`:

- `deterministic` (default; aliases `det`, `default`, `graph`; legacy archived stamps `agentic`, `agent`, and `agentic_graph_rag` normalize to `deterministic` for backward compatibility).
- `bayesian` (aliases `bn`, `probabilistic`).

`bind_disposition_mode` (`bot/app/config.py`) stamps `state["disposition_mode"]` on the first turn from `requested_disposition_mode` (when supplied) or `settings.disposition_mode`. Subsequent turns read the session's stamped mode and cannot overwrite it.

### How `deterministic` and `bayesian` differ

| Capability | `deterministic` | `bayesian` |
| --- | --- | --- |
| Factor candidate ordering | Tiered relevance ranker (`ordered_candidates`) | Bayesian network `rank_factors` (`bot/app/services/bayesian/route.py`); if floor is still open and the network returns a subset, preserves all eligible candidates under `heuristic` ordering |
| Open neighbourhood ask gate (`under cap`) | Blocks `advise` while `has_unknown_time_critical` or `has_unasked_mechanical_confirmation` is true | May `advise` once `coverage.ready_for_disposition` is true even if high-priority neighbourhoods remain open |
| Behaviour at `max_questions` cap | Emits `insufficient_info` if `has_unknown_time_critical` is true; otherwise forces `advise` | Forces `advise` from posterior distribution |
| Disposition brief (`_build_route_brief`) | Heuristic structural graph scorer + 3-factor specificity bar (`build_disposition_brief`) | `update_evidence` + `recommend_disposition` supplies `primary_condition`, `minimum_triage_level`, and `posteriors` |

`BayesianNotConfiguredError` while ranking factors or building the brief is never swallowed silently; it terminates the turn as a `tool_error` in `AgentTrace` with `GENERATOR_SYSTEM_FAILURE_TEXT`.

### Triage Acuity Levels

Briefs use three canonical patient triage levels (`VALID_ADVICE_LEVELS`):

- `emergency_care` — leading condition is `CES` / `Cauda equina syndrome`, `AAA`, or `DVT`.
- `routine_care` — leading condition is `Non-specific Mechanical Cause` (the prevalent fallback).
- `urgent_care` — every other leading red-flag condition (e.g., `Malignancy`, `Spinal infection`, `Vertebral fracture`).

`needs_assessment` is an internal placeholder only; any brief level outside `VALID_ADVICE_LEVELS` fails wording validation closed.

---

## 3. Locked Public API (`ChatResponse`) & Study Arms

Locked `ChatResponse` fields in `bot/app/schemas.py`:

- `session_id`, `response`, `citations`, `escalated`, `safety_reason`
- `question_mode`, `questions_asked`, `coverage_ready`
- `graph_traversal`, `intake_traversal`, `matched_factors`, `candidate_conditions`, `traversed_chunk_ids`
- `factor_matching_audit`, `clinical_checklist`, `extraction_history`, `turn_extraction`

Key invariants:

- **`question_mode`** is the sole ask-versus-advise flag (`True` when asking one floor slot, one ontology factor, or a bounded 3-slot chief-complaint bundle; `False` on disposition advice or supervisor locks such as hard-risk escalation, insufficient-info, closing symptom check, dormant reply, or generator failure).
- **`escalated`** is `True` exclusively on `RISK_CATALOG` hits (`suicide_self_harm`, `chest_pain`, `respiratory_distress`). Generator failures and high-acuity graph dispositions keep `escalated=False`.
- **`agent_trace`** is persisted in session JSON (and nested at `graph_traversal.agent_trace` on disposition turns) rather than exposed as a top-level `ChatResponse` field.
- **Participant graph hiding (`hide_participant_graphs` in `bot/app/session_enrichment.py`):** nulls `graph_traversal` and `intake_traversal` in the HTTP response on question, canned-dormant, and generator-failure turns while retaining full `intake_traversal` and audit trails on disk in session JSON.
- **Study arms remain display-only** over the identical engine (`Arm 1` plain text; `Arm 2` text + clinical reasoning summary on advice turns; `Arm 3` text + interactive Cytoscape graph on advice turns).

---

## 4. Coverage, Time-Critical, & Cap Gates (`route_supervisor.py`)

`supervise_commit(state, commit)` validates the agent's commit JSON deterministically without calling an LLM, applying overrides in strict order:

1. **Protocol shape:** `commit` must be a `dict` with boolean `question_mode` and must not contain `final_answer`, `patient_response`, or `act`.
2. **Question cap (`questions_asked >= settings.max_questions`) — checked before coverage overrides:**
   - Never asks another question at or above `max_questions`.
   - On `deterministic`, if `has_unknown_time_critical` (`bot/app/orchestrator/relevance_ranker.py`) is true, returns `action="insufficient_info"` (`INSUFFICIENT_INFO_REASON`). Otherwise forces `action="advise"`.
   - On `bayesian`, always forces `action="advise"`.
3. **Debug override:** `force_factor_ask` (if set on state or `settings`) forces an ask for that ontology factor when askable.
4. **Mandatory ask gate (`must_ask` while `questions_asked < max_questions`):**
   - Required HPI floor (`coverage.ready_for_disposition`): `age`, `sex`, `comorbidities`, and—for the consolidated chief complaint—`symptom_quality`, `symptom_severity`, `symptom_duration`, `provocative`, and `palliative`. Hard `RISK_CATALOG` hits and `max_questions` are the only exceptions to an incomplete floor.
   - On `deterministic`, `must_ask` also remains true while `has_unknown_time_critical` (unasked askable factors one hop from a clinical finding in a profile `time_critical_conditions` neighbourhood: `CES`, `AAA`, `DVT` for low-back) or `has_unasked_mechanical_confirmation` is true (a bounded quota of up to 3 recorded mechanical confirmation factors once no serious neighbourhood is open: one core load-sensitive feature at a time starting with `Movement-related pain` until any core feature is affirmed, plus `Prior similar episodes` and `Heavy lifting`; weak nonspecific factors do not hold the gate open).
   - When `must_ask` is true and the agent commits `question_mode: false` or an invalid target, the supervisor overrides to `ranked[0]` (`route_fallback:...`).
5. **Closing symptom prompt:** Before delivering `advise` or `insufficient_info`, `offer_closing_prompt` asks once whether any other symptoms remain (`awaiting_closing_symptoms`), keeping `session_phase` in `intake` until answered.

---

## 5. Bounded 3-Slot Symptom Bundles & Multi-Slot Enrichment

### Asking a 3-slot bundle

`evaluate_checklist_coverage` (`bot/app/orchestrator/coverage.py`) consolidates symptoms to one chief complaint (`consolidate_symptom_instances`). When `newly_elicited_symptom_id` indicates that the chief complaint's display name is newly introduced on this turn, the agent may bundle up to **three** missing slots from:

- `symptom_quality`, `symptom_severity`, `symptom_duration`, `provocative`, `palliative`

Rules:

- Never bundle `age`, `sex`, `comorbidities`, ontology `Factor` asks, clarifying answers, or multiple `symptom_id`s.
- Patient copy must open with `I'd like to know more about [display_name].` (minor contractions/punctuation permitted) and include intent cues for **every** selected slot (`bundle_text_ok`). If any slot is missing from model output, `_enforce_ask_text` substitutes `planned_bundle_text`.
- `questions_asked` increments once for the bundled turn.

### Multi-slot enrichment & answer credit

- **Volunteered regex extraction (`credit_volunteered_slots`):** extracts independent spans per slot. When `last_asked_slots` has multiple entries, it never dumps the whole reply into the first slot; unaddressed slots stay open for later turns.
- **LLM checklist overseer (`propose_checklist_enrichment` in `bot/app/services/intake_enricher.py`):**
  - Receives an **open-slot definition card** listing every still-missing floor slot (`floor_slot_definition`).
  - Evaluates `slot_updates` (`accepted`, `empty`, `not_addressed`, `unusable`) across all open floor slots—for example, closing both `provocative` and `palliative` as `empty` (`"N/A"`) when the patient reports unchanging pain (`"always the same"`), without inventing unstated mechanisms (`activity`, `movement`, `rest`, `position`) or denying unrelated `asked_factor`s.
  - Materializes `empty` updates directly as protected `text="N/A"` rows (`na_slot_protected`) and requires a matching `this_turn_fact_ids` row before honoring `accepted`.
  - Emits `intake_ack` only when `>= 1` row was applied/materialized this turn and no ungrounded mechanism words appear; drops `chart_text` rewrites that introduce `>3`-char words absent from both the user message and target row.
  - Runs `credit_asked_slot_answer` strictly as a post-enricher offline fallback when `enrichment.status == "unavailable"` on single-slot turns.

---

## 6. Topic-Grounded Rephrase (`/api/v1/rephrase`)

`rephrase_session_message` (`bot/app/services/rephrase.py`) rewrites one `question_mode=True` assistant bubble without re-running LangGraph or incrementing `questions_asked`:

1. **Monotonic bubble binding:** `save_session` (`bot/app/session_store.py`) allocates monotonic `msg_{seq:03d}_u` / `msg_{seq:03d}` IDs backed by `next_turn_id_seq` (surviving `messages[-40:]` window trimming) and stamps `newest_paired_assistant_id` onto the appended `intake_history` row.
2. **Row-local context:** Rephrase looks up the target bubble's own `intake_history` row by `message_id`—never reading the latest orchestrator state, so earlier bubbles in a conversation rephrase against the clinical question they actually asked.
3. **Prompt grounding & shape validation:** `_topic_for_row` formats `slot_intake_brief` descriptions for `slots_being_asked` / `slot_being_asked` or `FactorQuestionSpec.intent` for `asked_factor` and passes them into `rephrase_assistant_text` (`bot/app/services/intake_llm.py`). `_rephrase_matches_row` performs a pure shape check (`bool(stripped)` and `len(stripped) <= REPHRASE_MAX_CHARS`, `1200` chars) and rejects identical text (with one retry inside `rephrase_assistant_text`).
4. **HTTP status contract (`bot/app/main.py`):**
   - `200` with `rephrased=True` when accepted (patching the latest LangGraph checkpoint `AIMessage` if the newest bubble changed).
   - `200` with `rephrased=False` and the original text when shape/identical validation rejects the candidate.
   - `400` when the target bubble is not a question (`not_question`), `404` when session/message is missing (`not_found`), `409` when already rephrased (`already`), and `503` when the generator backend is unavailable (`unavailable`).

---

## 7. `route` Two-Step JSON Protocol, Provenance, & Chart Writes

### Two-step protocol (`route_loop.py`)

`run_route_turn` separates decision commitment from patient phrasing:

1. **Optional tool calls (`phase == "commit"`):** JSON `{"action": "<tool_name>", "action_input": {...}}`.
   - Read-only ontology tools (`bot/app/services/agentic_graph_rag/tools.py`): `get_matched_factors`, `list_touched_conditions`, `get_factor_paths`, `get_condition_evidence`. (`search_evidence` is disallowed on `route` turns so raw source paragraphs never enter the prompt; `checklist_notes` is prompt-injected directly.)
   - Chart-write tool: `update_checklist` (`bot/app/services/agentic_graph_rag/route_chart.py`).
   - Exact duplicate `(action, action_input)` calls return `"duplicate_call rejected"` in-memory without consuming tool budgets.
2. **Commit step (`phase == "commit"`):** JSON `{"question_mode": bool, ...}` containing at most one of `slot_being_asked`, `slots_being_asked`, or `asked_factor` when `question_mode` is `true`, and omitting ask targets when `false`. Emitting `final_answer` or `patient_response` in the commit step is rejected (`invalid_commit`).
3. **Reply step (`phase == "reply"`):** JSON `{"patient_response": "...", "named_factors": [...], "named_conditions": [...], "cited_chunk_ids": [...]}`.
   - **On `ask`:** single-target turns (`len(decision.slots) <= 1`) include at most one turn-context directive (`patient_question_brief`, polite `UNUSABLE_REPLY_PREFIX` when `slot_reply == "unusable"`, or grounded `intake_ack`) followed by `Planned question: {decision.planned_text}` as the final line. `_publish` clears prior advice state (`evidence`, `graph_traversal`, `matched_factors`, `candidate_conditions`, `traversed_chunk_ids`, `factor_matching_audit`) before recording `intake_traversal`.
   - **On `advise`:** `_build_route_brief` runs Chroma retrieval (`retrieve_rag_chunk_matches` when `settings.rag_load` is true), attaches the structural graph trace (`attach_structural_trace`), builds `state["evidence"]` (populating `ChatResponse.citations`), and constructs `disposition_brief`. `_brief_observation` passes only `primary_condition`, `minimum_triage_level`, path lines, and `chunk_ids`—keeping Bayesian `posteriors` in `data` / session JSON and off the model prompt.

### Provenance (`provenance.py`)

`AgentTrace` partitions graph factors into three disjoint sets:

- `observed_factors` — affirmed in `factor_states` or `matched_factors`; may be stated as present.
- `denied_factors` — denied in `factor_states`; may be described only as absent.
- `explored_factors` — seen on graph-tool paths without patient affirmation or denial; may be asked about or used conditionally, never asserted as present.

Every canonical ontology factor or condition named in `patient_response` (and every entry in `named_factors`, `named_conditions`, `cited_chunk_ids`) must be grounded in retrieved path lines, `checklist_notes`, or (on advice turns) the disposition brief's `primary_condition` / `matched_factors`.

### Chart writes (`route_chart.py`)

- **Row ownership:** Enricher operations stamp `source="enricher"`. `update_checklist` stamps `source="llm"` on additions and rejects `modify` or `delete` on any row whose `source != "llm"`, preserving encoder and enricher facts. Every `delete` attempt (accepted or rejected) is recorded in the audit log with `id`, `previous_text`, `outcome`, and `reason`.
- **Budget & refresh:** At most `MAX_NOTE_CHANGES_PER_TURN = 3` accepted changes per turn. Any accepted checklist or polarity write immediately reruns `evaluate_coverage_node` so coverage, `factor_states`, and `checklist_notes` are fresh before commit.
- **Span-grounded polarity (`supported_polarity`):** `set_polarity` requires a positive-width span hit in the current user message via `_synonym_span` (`factor_answers.py`) or `map_span_into_message` (`factor_polarity.py`), scored with `polarity_for_span`. Zero-width spans and `polarity_for_factor_reply` are never used as chart-write support, and an existing `affirmed` state cannot be overwritten unless the current message explicitly denies that factor.

### `route` Limits & Failure Handling

Configured in `bot/app/config.py`:

| Environment Variable | Default |
| --- | --- |
| `TRI_BACK_ROUTE_MAX_GRAPH_CALLS` | `6` |
| `TRI_BACK_ROUTE_MAX_MATCHED_FACTOR_CALLS` | `1` |
| `TRI_BACK_ROUTE_MAX_TOUCHED_CONDITION_CALLS` | `1` |
| `TRI_BACK_ROUTE_MAX_FACTOR_PATH_CALLS` | `2` |
| `TRI_BACK_ROUTE_MAX_CONDITION_EVIDENCE_CALLS` | `2` |
| `TRI_BACK_ROUTE_MAX_BRIEF_CALLS` | `1` |
| `TRI_BACK_ROUTE_MAX_CHECKLIST_WRITE_CALLS` | `1` |
| `TRI_BACK_ROUTE_MAX_FACTORS_PER_PATH_CALL` | `6` |
| `TRI_BACK_ROUTE_MAX_PATHS_PER_RESULT` | `12` |
| `TRI_BACK_ROUTE_MAX_DISTINCT_PATHS` | `24` |
| `TRI_BACK_ROUTE_MAX_MODEL_CALLS` | `9` |
| `TRI_BACK_ROUTE_MAX_REPAIR_CALLS` | `1` |
| `TRI_BACK_ROUTE_MAX_OBSERVATION_CHARS` | `1400` |
| `TRI_BACK_ROUTE_MAX_NOTES_CHARS` | `1200` |
| `TRI_BACK_ROUTE_MAX_REPLY_CHARS` | `1200` |
| `TRI_BACK_ROUTE_HISTORY_TURNS` | `4` |
| `TRI_BACK_ROUTE_TIMEOUT_SEC` | `45` |

Explicit `AgentTrace` failure/recovery statuses: `invalid_commit`, `invalid_reply`, `tool_error`, `timeout`, `wording_failed`, `recovered_after_repair`, and `limit_reached`. Unrecovered protocol, tool, timeout, limit, or wording failures set `generator_failed=True`, return `GENERATOR_SYSTEM_FAILURE_TEXT` (never clinical level-fallback sentences), skip wording checks on that canned string, and keep `session_phase` in `intake`.

---

## 8. Wording Checks & Locked-Voice Surfaces (`wording_checks.py`)

All patient-facing phrase rules live in `bot/app/services/wording_checks.py`:

- **Abbreviation-safe sentence splitting (`split_sentences`):** masks clinical and prose abbreviations (`e.g.`, `i.e.`, `Dr.`, `vs.`, `mod.`, decimals, ellipses) before splitting on terminal punctuation.
- **Negation-aware phrase detection (`phrase_is_affirmative`):** a phrase counts as affirmative only when no negation (`not`, `no`, `don't`, `do not`, `cannot`, `can't`, `without`) precedes it in the same sentence.
- **Banned patient tokens (`patient_text_banned`):** blocks `knowledge graph`, `ontology`, and whole-token `AAA`, `CES`, or `DVT` (`process` does not match `CES`; `ER`/`ED` are matched as whole tokens). Also blocks numeric percentages (`%`, `percent`) and `probability`, `posterior`, `likelihood` on advice turns.
- **Question-turn care ban (`question_recommends_care`):** blocks affirmative emergency, routine-care, or self-care recommendations during `ask` turns.
- **Acuity obligations & conditional safety nets (`advice_failures`, `_main_recommendation`):**
  - `routine_care` requires affirmative `"routine care"` in the main recommendation; higher-acuity language is allowed only in conditional safety-net clauses (`if`, `unless`, `should you`, `in case` paired with red-flag/escalation cues).
  - `urgent_care` requires `"urgent care"`, `"urgent care clinic"`, or `"same-day appointment"` plus `"today"` or `"same day"` in the main recommendation, with emergency wording restricted to conditional safety nets. Empathic situational openers (`"If this has been bothering you all week, please visit an urgent care clinic today."`) remain part of the main recommendation unless their conditional head contains an escalation cue.
  - `emergency_care` requires an affirmative emergency destination (`emergency department`, `emergency room`, `emergency services`, `ER`, `ED`) plus `"now"` or `"immediately"`, with no lower-acuity plan.
- **Repair & locked-surface fallbacks:** `route_loop` permits at most `TRI_BACK_ROUTE_MAX_REPAIR_CALLS` (`1`) repair pass, logging `recovered_after_repair` if fixed or failing closed to `GENERATOR_SYSTEM_FAILURE_TEXT`. Deterministic supervisor surfaces (`hard_risk_patient_text`, `insufficient_info_patient_text`, `dormant_patient_text` in `bot/app/services/locked_voice.py`) validate optional LLM phrasing against their obligation checks and fall back to canonical canned copy (`apply_policy` text, `INSUFFICIENT_INFO_TEXT`, `DORMANT_FOLLOWUP_TEXT`).
