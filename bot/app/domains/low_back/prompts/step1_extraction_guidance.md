<!--
Low-back pain domain addendum for AMIE Step 1 (Analyze & Ground).
Injected into build_analyze_messages() in bot/app/services/amie_kg/analyzer.py.
-->
4. Threshold rules (whenever age or pain rating/severity is stated, emit BOTH the HPI chart_updates entry AND the KG factor_updates entry):
   - Age stated -> emit chart_updates slot="age" AND factor_updates factor="Age over 50" (state="affirmed" ONLY if age > 50 or explicitly over 50 / in fifties+; state="denied" if age <= 50).
   - Pain rating/severity stated -> emit chart_updates slot="symptom_severity" AND factor_updates factor="Severe pain" (state="affirmed" ONLY if pain rating >= 7/10 or explicitly severe/excruciating/unbearable; state="denied" if < 7/10 or mild/moderate).
5. Mechanical pain-behavior cues: when the patient positively volunteers a clear mechanical pattern, also record the matching canonical KG factor alongside any HPI chart_updates using their exact positive evidence_span (e.g., pain changing with bending/twisting/movement -> Movement-related pain; easing with rest or posture change -> Pain relieved by rest / Position change relief; coming and going or varying through the day -> Fluctuating pain; starting after ordinary lifting, bending, or getting up without major trauma -> Activity-related onset). Do NOT infer these from silence or from negated statements alone (e.g., 'not constant' denies Constant pain without automatically affirming Fluctuating pain).
6. Clarification example: if the patient asks a clarifying question (e.g. "what do you mean by saddle numbness?"), copy it verbatim into patient_question.
