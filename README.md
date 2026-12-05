# 🍙 DayBento — 1-Minute Daily Bento OS

Built for **JustBuildLah with Gemini 4 for Everyone** (Singapore, Dec 5, 2026).

DayBento turns 15 messy words (or a quick voice brain-dump / photo) into an organized, gamified daily dashboard—combining **Daily Fuel**, **Today I Learned (TIL) Sparks**, **Mood & Energy-Aware Tasks**, **Mochi Study Assistant**, **30s MCQ Flash Quizzes**, **7-Day & Monthly Consolidation Graphs**, and a downloadable **DayBento Wrapped Effort Card**.

## Powered by Gemini (`google-genai` SDK)
- `POST /api/journal-to-tasks` — Single consolidated structured-JSON call (`DailySnapshotResponse`) extracting recap, mood/energy, food log (strict anti-hallucination), TIL spark, daily quest, and bucketed tasks (`must_do`, `quick_win`, `later`).
- `POST /api/split-task` — Breaks intimidating tasks into a 2-minute starter + micro-steps.
- `POST /api/mochi-chat` — Context-aware study & productivity companion (`Explain Simply`, `25m Plan`, `Deepen TIL`, 1-click Save to Knowledge Jar).
- `POST /api/til-quiz` — Generates 4-option A/B/C/D MCQ flash quizzes from your Knowledge Jar.

## Architecture & Cloud Run Readiness
- **Stateless Python 3.12 + FastAPI + Uvicorn** (`0.0.0.0:${PORT:-8080}`, `GET /healthz` → `200 {"status": "ok"}`).
- **Browser-Private Persistence:** Personal journals, Fuel logs, Knowledge Jar, Mochi Coins, and monthly history live in `localStorage` with JSON Export/Import—never stored on the server.
- **Security:** Reads `GEMINI_API_KEY` from Google Cloud Secret Manager / env vars, enforces input caps + per-IP rate limiting, and never logs raw journal entries.

## Quick Local Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="YOUR_KEY"
uvicorn main:app --host 0.0.0.0 --port 8080
```
