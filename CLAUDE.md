# Cloud Run Deployment Rules & Project Guardrails

- Bind the HTTP server to `0.0.0.0` and read `PORT` from environment variables (default `8080`).
- Keep the app strictly stateless; do not rely on local container disk across restarts (persist user daily snapshots, fuel logs, TIL sparks, tasks, XP, and streaks in browser `localStorage` with JSON Export/Import).
- Include a `GET /healthz` route returning HTTP `200` with `{"status": "ok"}` (never call Gemini inside `/healthz`).
- Use the official `google-genai` SDK (`from google import genai`) and Gemini models exclusively; never recommend or call non-Gemini AI models.
- Read `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.8-flash`), and `BADGE_TEXT` from environment variables; never hardcode API keys or bake `.json` IAM service account keys into container images.
- Use Pydantic structured JSON outputs (`response_mime_type="application/json"`, `response_schema=...`) for Gemini responses.
- Never log raw user journal text or uploaded image bytes to stdout/Cloud Run logs.
- Enforce lightweight abuse protections (input length cap, image size cap, per-IP rate limit) for public `--allow-unauthenticated` Cloud Run demos.
- Include a clean `Dockerfile` (`python:3.12-slim`) and `requirements.txt`.
