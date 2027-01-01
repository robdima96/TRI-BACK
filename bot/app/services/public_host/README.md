# TRI-BACK public hosting

Shared with the running bot (always):

- `api_auth.py` — Bearer `TRI_BACK_BOT_API_KEY` authentication and in-memory sliding-window rate limits on `POST /api/v1/chat` and `POST /api/v1/rephrase`.

## Auth & Rate-Limit Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRI_BACK_BOT_API_KEY` | unset | Shared Bearer secret checked on `POST /api/v1/chat` and `POST /api/v1/rephrase` |
| `TRI_BACK_ALLOW_OPEN_API` | `0` | When `1`, allows an empty `TRI_BACK_BOT_API_KEY` (local development and tests only; keep `0` in hosted deployments) |
| `TRI_BACK_CHAT_RATE_LIMIT` | `60` | Maximum requests per session per sliding window (`0` disables rate limiting; client IP bucket allows 3× the session limit) |
| `TRI_BACK_CHAT_RATE_WINDOW_SEC` | `60` | Sliding-window duration in seconds |

Local development is unchanged: run `uvicorn` on `127.0.0.1:8001`, then start Reflex in `prototypes/tri_back_study_app` (see `prototypes/tri_back_study_app/readme.txt`).
