# TRI-BACK (v0.1.5)

TRI-BACK is software from the **DigiMSK Lab**, Department of Physical Therapy, Faculty of Medicine, University of British Columbia. It is a prototype for low-back virtual triage designed for research purposes. It is not a medical device and does not provide a diagnosis.

Three apps in one project:

| App | Folder | Role |
|-----|--------|------|
| **Bot backend** | [`bot/`](bot/) | FastAPI + LangGraph chatbot API (`AMIE-KG` + pluggable `DomainPack`s) |
| **Study prototype** | [`prototypes/tri_back_study_app/`](prototypes/tri_back_study_app/) | Reflex UI (login, chat, admin) |
| **Session lab** | [`Evaluation/`](Evaluation/) | Local browser for session JSON and evaluation runs |

Shared Cytoscape graph-viewer assets live in [`shared/tri_back_cytoscape/`](shared/tri_back_cytoscape/) and are synced to downstream apps with [`scripts/sync_tri_back_cytoscape.py`](scripts/sync_tri_back_cytoscape.py).

See [`bot/README.md`](bot/README.md), [`prototypes/tri_back_study_app/readme.txt`](prototypes/tri_back_study_app/readme.txt), and [`Evaluation/readme.txt`](Evaluation/readme.txt) for local run details (macOS, Linux, and Windows). All apps require **Python 3.11+**, and environment variables use the `TRI_BACK_*` prefix.

## Local use (admin)

1. Copy [`prototypes/tri_back_study_app/.env.example`](prototypes/tri_back_study_app/.env.example) to `.env` in that folder. Set `TRI_BACK_ADMIN_PASSWORD` to a password you choose. Keep `CHATBOT_BASE_URL=http://127.0.0.1:8001`.
2. Copy [`bot/.env.example`](bot/.env.example) to `bot/.env`. Keep `TRI_BACK_ALLOW_OPEN_API=1` for local chat without an API key, and fill in your Vertex / OpenAI-compatible / graph settings as described in [`bot/README.md`](bot/README.md).
3. Start the **bot** on port **8001** (see [`bot/README.md`](bot/README.md)). Wait until `http://127.0.0.1:8001/ready` is up.
4. Start the **study prototype** (see [`prototypes/tri_back_study_app/readme.txt`](prototypes/tri_back_study_app/readme.txt)) — UI on port **3000**.
5. Open http://localhost:3000 and sign in on the **Admin** tab (username `admin`, password from your `.env`).

The study app creates an empty local SQLite database on first start (no pre-seeded accounts). Optional: **Session lab** on port **8765** ([`Evaluation/readme.txt`](Evaluation/readme.txt)).

## License

Copyright The University of British Columbia (DigiMSK Lab). Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE).
