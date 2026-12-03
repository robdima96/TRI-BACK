# Offline route contract eval (2026-12-02)

Conversation control uses the unified `route` pipeline exclusively.
The generator is offline. Route replies come from a fixture writer that echoes the planned question or the brief level. Scoring uses `wording_checks.py` and `hits_for_clinical_path` — no second model.

Passed 16 of 16.

| Fixture | Result | Detail |
| --- | --- | --- |
| benign_low_back | pass | catalog hits empty; process passes; CES as a token is banned |
| routine_safety_net | pass | conditional emergency passes; unconditional emergency fails |
| legal_three_slot_bundle | pass | sent=True once=True credit=True rephrase=True id=msg_000 |
| illegal_cross_symptom_bundle | pass | fallback question_mode=True slots=[] |
| explored_factor_not_asserted | pass | status=wording_failed failed=True |
| urgent_care_malignancy | pass | level=urgent_care checker=ok route=This needs to be seen today. Please go to an urgent care clinic or book a same-d |
| insufficient_info_at_cap | pass | route=insufficient_info_time_critical [] |
| bayesian_advise_with_high_priority_open | pass | injected empty Bayesian network; route=coverage_complete |
| invalid_commit | pass | status=invalid_commit |
| final_answer_rejected | pass | status=invalid_commit |
| tool_error | pass | status=tool_error |
| timeout | pass | status=timeout |
| limit_reached | pass | status=limit_reached |
| hard_risk_chest_pain | pass | route matched the gate |
| benign_graph_turn | pass | route matched the gate |
| mechanical_low_back | pass | route: n=11 mean=0.02s questions_asked=10 question_mode=False reason=closing_symptom_prompt / factor/condition strings: ['Diabetes'] |
