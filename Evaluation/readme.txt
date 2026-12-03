TRI-BACK — Session lab and patient-dialogue evaluation
=======================================================

WHAT IT IS
----------
A local FastAPI app for developers. It does not talk to study participants.

Two modes, switched from the bar on every page:

- Sessions. Reads bot session JSON from ../bot/data/sessions. Open a row for
  the transcript, hover detail, checklist, orchestrator, disposition, factor
  audit, and raw payloads.
- Manual chat. Posts each message to the bot (POST /api/v1/chat) and shows the
  saved session with the same hover. Those sessions also appear in the list.
- Patient dialogues. Runs OSCE cards through the patient agent, keeps one bot
  log, and renders it as the three study arms. The metrics page edits the
  system prompt and the conversation knobs. Stage A probes the patient model
  without the bot. Stage B runs the best settings on three pilot cards that
  are not the bank cards.

The patient agent lives in patient_agent/ inside this folder. That tree stays
off Git. If it is not on the machine, the session list and manual chat still
work, and the dialogue pages say so.


HOW TO RUN LOCALLY
------------------
Start the bot on http://127.0.0.1:8001 if you want live chat or live dialogues.

Chat calls use the same credential as the study app. Copy .env.example to
.env and set TRI_BACK_BOT_API_KEY to the same value as the bot. That file is
gitignored. Each person uses their own key. Restart this app after changing it.
The request sends Authorization: Bearer, and the Cloud Run identity header
when the bot URL is a hosted https address.

TRI_BACK_BOT_URL in .env points the dialogues at a hosted bot. It overrides
the bot URL saved with a run. Vertex settings in .env override bot/.env.
A relative GOOGLE_APPLICATION_CREDENTIALS is read from this folder.

  cd Evaluation
  pip install -r requirements.txt
  uvicorn app:app --host 127.0.0.1 --port 8765

Or double-click start.bat (Windows) or start.command (Mac). It makes .venv,
installs requirements.txt when it changes, and opens the browser. Bot calls
use httpx, so the python.org Mac installer can reach the hosted bot.

Open:  http://127.0.0.1:8765

Relative card paths (the default is "cards") are read from this folder.

Derived transcripts are written under Evaluation/outputs/ and are not committed.
The bot does not take a temperature setting here. Patient temperature is sent
only when "Send temperature" is checked, and Vertex records whether it applied.


RELATED
-------
- Bot backend:   ../bot/readme.txt
- Study UI:      ../prototypes/tri_back_study_app/readme.txt
