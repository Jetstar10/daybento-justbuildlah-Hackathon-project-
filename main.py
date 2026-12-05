import base64
import binascii
import html
import json
import logging
import os
from pathlib import Path
import threading
import time
from collections import defaultdict, deque
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("daybento")

BASE_DIR = Path(__file__).resolve().parent


def _load_local_dotenv() -> None:
    """Load local .env for dev without overriding real environment variables (e.g. Cloud Run)."""
    env_path = BASE_DIR / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


_load_local_dotenv()

app = FastAPI(title="DayBento — 1-Minute Daily Consolidator")
logger.info(
    "DayBento startup model=%s api_key_configured=%s",
    os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
    bool(os.environ.get("GEMINI_API_KEY", "").strip()),
)

# Configuration & guardrails
MAX_INPUT_CHARS = 2000
MAX_TASK_TITLE_CHARS = 300
MAX_IMAGE_BYTES = 4 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/heic"}
RATE_LIMIT_WINDOW_SECONDS = 60

_client_lock = threading.Lock()
_cached_client: Optional[genai.Client] = None
_cached_key: Optional[str] = None

_rate_lock = threading.Lock()
_rate_buckets: Dict[str, deque] = defaultdict(deque)


def get_model_id() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def get_badge_text() -> str:
    return os.environ.get("BADGE_TEXT", "POWERED BY GOOGLE GENAI SDK & CLOUD RUN")


def get_rate_limit_per_min() -> int:
    try:
        return max(1, int(os.environ.get("RATE_LIMIT_PER_MIN", "20")))
    except ValueError:
        return 20


def get_genai_client() -> genai.Client:
    global _cached_client, _cached_key
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured on the server.",
        )
    with _client_lock:
        if _cached_client is None or _cached_key != api_key:
            _cached_client = genai.Client(api_key=api_key)
            _cached_key = api_key
        return _cached_client


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def check_rate_limit(request: Request) -> None:
    ip = _extract_client_ip(request)
    limit = get_rate_limit_per_min()
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_buckets[ip]
        while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Too many requests right now. Please wait a few seconds and try again.",
            )
        bucket.append(now)


# --- Pydantic Schemas ---


class FoodItem(BaseModel):
    meal_slot: Literal["breakfast", "lunch", "dinner", "snack", "drink"]
    item: str = Field(..., description="Short name of the meal, snack, or drink")
    emoji: str = Field(..., description="Single matching food or drink emoji")
    vibe_tag: str = Field(..., description="1-2 word vibe tag like balanced, caffeine, comfort, light")


class TilSpark(BaseModel):
    topic: str = Field(..., description="Short 2-5 word topic title")
    takeaway: str = Field(..., description="Crisp 1-sentence takeaway of what was learned")
    category: str = Field(..., description="Single word category like tech, life, habit, health, work")


class TaskItem(BaseModel):
    title: str = Field(..., description="Actionable, concise task title")
    bucket: Literal["must_do", "quick_win", "later"]
    category: str = Field(..., description="Single word tag like work, study, life, health, errands")
    est_minutes: int = Field(..., ge=1, le=240)
    first_tiny_step: str = Field(..., description="Concrete 2-minute action to start immediately")
    xp: int = Field(..., ge=5, le=100)


class DailySnapshotResponse(BaseModel):
    journal_summary: str = Field(..., description="Crisp 1-sentence summary of the user's day")
    mood_label: str = Field(..., description="Short 1-2 word mood label like Calm Focus, Tired, Upbeat")
    mood_emoji: str = Field(..., description="Single emoji matching the mood")
    energy_level: Literal["low", "medium", "high"]
    food_log: List[FoodItem] = Field(default_factory=list)
    til_spark: Optional[TilSpark] = None
    quest_title: str = Field(..., description="Fun short daily quest title")
    encouragement: str = Field(..., description="Warm, concise 1-sentence encouragement matching tone")
    tasks: List[TaskItem] = Field(default_factory=list)


class JournalRequest(BaseModel):
    journal_text: str = ""
    tone: Literal["playful", "calm", "coach"] = "playful"
    image_base64: Optional[str] = None
    image_mime_type: Optional[str] = None


class SplitTaskRequest(BaseModel):
    task_title: str
    energy_level: Literal["low", "medium", "high"] = "medium"
    tone: Literal["playful", "calm", "coach"] = "playful"


class TaskSplitResponse(BaseModel):
    two_min_starter: str = Field(..., description="An effortless 2-minute physical first action")
    micro_steps: List[str] = Field(..., description="3 to 4 tiny, concrete follow-up steps")
    pep_talk: str = Field(..., description="Short 1-sentence encouraging nudge")


class QuizSparkInput(BaseModel):
    topic: str
    takeaway: str


class QuizRequest(BaseModel):
    sparks: List[QuizSparkInput] = Field(default_factory=list)
    journal_summary: str = ""


class _GeminiQuizQuestion(BaseModel):
    question: str = Field(..., description="Snappy trivia question under 16 words")
    option_a: str = Field(..., description="Choice A under 10 words")
    option_b: str = Field(..., description="Choice B under 10 words")
    option_c: str = Field(..., description="Choice C under 10 words")
    option_d: str = Field(..., description="Choice D under 10 words")
    correct_index: int = Field(..., description="0 for A, 1 for B, 2 for C, 3 for D")
    fun_fact: str = Field(..., description="Short 1-sentence reinforcement note")


class _GeminiQuizResponse(BaseModel):
    questions: List[_GeminiQuizQuestion]


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    fun_fact: str


class QuizResponse(BaseModel):
    questions: List[QuizQuestion]


class MochiTurn(BaseModel):
    role: Literal["user", "mochi"]
    text: str


class MochiChatRequest(BaseModel):
    message: str
    mode: Literal["chat", "eli5", "feynman", "study_plan", "deepen"] = "chat"
    energy_level: Literal["low", "medium", "high"] = "medium"
    open_tasks: List[str] = Field(default_factory=list)
    til_topic: str = ""
    til_takeaway: str = ""
    history: List[MochiTurn] = Field(default_factory=list)


class MochiChatResponse(BaseModel):
    reply: str = Field(..., description="Helpful, concise study/daily response from Mochi (2-5 short sentences or bullets)")
    suggested_spark: Optional[TilSpark] = Field(
        default=None,
        description="Optional crisp study takeaway the user can save to their Knowledge Jar with 1 click",
    )
    follow_up_chip: str = Field(..., description="Short 3-6 word suggested next prompt for the user")


def _map_genai_error(exc: Exception) -> HTTPException:
    msg = str(exc)
    lower = msg.lower()
    if "429" in msg or "resource_exhausted" in lower or "quota" in lower:
        return HTTPException(
            status_code=429,
            detail="Gemini rate limit reached. Wait a few seconds and try again.",
        )
    if "402" in msg or "payment" in lower:
        return HTTPException(
            status_code=402,
            detail="Gemini API billing/credit check required for the configured key.",
        )
    if "401" in msg or "403" in msg or "api key" in lower or "permission" in lower:
        return HTTPException(
            status_code=503,
            detail="Gemini API authentication failed. Verify GEMINI_API_KEY configuration.",
        )
    return HTTPException(
        status_code=502,
        detail="Gemini temporarily failed to organize your entry. Please try again.",
    )


def _decode_optional_image(
    image_base64: Optional[str], image_mime_type: Optional[str]
) -> Optional[types.Part]:
    if not image_base64:
        return None
    mime = (image_mime_type or "image/jpeg").strip().lower()
    if mime not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use JPEG, PNG, WEBP, or HEIC.",
        )
    raw_b64 = image_base64.strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.")
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Image is too large (max 4 MB). Please upload a smaller photo.",
        )
    return types.Part.from_bytes(data=image_bytes, mime_type=mime)


# --- Routes ---


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/api/journal-to-tasks", response_model=DailySnapshotResponse)
def journal_to_tasks(req: JournalRequest, request: Request):
    check_rate_limit(request)

    text = (req.journal_text or "").strip()
    if len(text) > MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Entry is too long ({len(text)} chars). Please keep it under {MAX_INPUT_CHARS} characters.",
        )

    image_part = _decode_optional_image(req.image_base64, req.image_mime_type)
    if not text and image_part is None:
        raise HTTPException(
            status_code=400,
            detail="Write a few words about your day or attach a meal/note photo to organize.",
        )

    client = get_genai_client()
    model_id = get_model_id()

    tone_guide = {
        "playful": "Warm, upbeat, RPG-lite Daily Quest vibe—fun without being cheesy.",
        "calm": "Gentle, grounding, minimalist, zero guilt, soft clarity.",
        "coach": "Crisp, motivating, energetic focus—momentum over perfection.",
    }[req.tone]

    prompt = (
        "You are DayBento, an effortless 1-minute daily consolidator. "
        "The user gives a short, casual brain-dump (and optionally a photo of their meal or handwritten notes).\n"
        f"Tone style: {tone_guide}\n\n"
        "Strict anti-hallucination rules (CRITICAL):\n"
        "1. journal_summary: 1 crisp sentence (under 18 words) summarizing ONLY what the user actually wrote or showed.\n"
        "2. mood_label, mood_emoji, energy_level: infer realistically ('low', 'medium', or 'high') from their wording.\n"
        "3. food_log: ONLY include meals, snacks, or drinks EXPLICITLY named in the user's input OR visibly shown in the attached photo. "
        "NEVER guess, assume, or invent any food or drink (e.g., never add coffee/kopi/meals if the user did not mention them). Return [] if none.\n"
        "4. til_spark: ONLY include a 'Today I Learned' spark if the user EXPLICITLY mentioned learning, discovering, or realizing something new. "
        "Otherwise return null—never invent a learning.\n"
        "5. tasks: extract ONLY actionable tasks explicitly mentioned or clearly implied as something the user needs to do (0 to 6 tasks max; do NOT invent unrelated errands). "
        "Assign each task a bucket: 'must_do' (important/urgent today), 'quick_win' (fast <=15 min easy win), or 'later' (low urgency / optional). "
        "Assign a crisp 1-word category tag (e.g. work, study, health, errands, life, creative). "
        "If energy_level is 'low', prefer 'quick_win' for smaller items. "
        "Every task MUST have an actionable 'first_tiny_step' achievable in 2 minutes and XP between 10 and 50.\n"
        "6. quest_title & encouragement: keep ultra-punchy and match the requested tone.\n\n"
        f"User input:\n{text if text else '(No text provided; extract strictly from the attached photo.)'}"
    )

    contents = [image_part, prompt] if image_part is not None else prompt
    started = time.monotonic()

    try:
        response = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DailySnapshotResponse,
                temperature=0.4,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            result = response.parsed
            if isinstance(result, dict):
                result = DailySnapshotResponse.model_validate(result)
        else:
            result = DailySnapshotResponse.model_validate(json.loads(response.text))
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("journal_to_tasks error type=%s", type(exc).__name__)
        raise _map_genai_error(exc)

    latency_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "journal_to_tasks ok model=%s latency_ms=%d tasks=%d food=%d has_til=%s has_image=%s",
        model_id,
        latency_ms,
        len(result.tasks),
        len(result.food_log),
        result.til_spark is not None,
        image_part is not None,
    )
    return result


@app.post("/api/split-task", response_model=TaskSplitResponse)
def split_task(req: SplitTaskRequest, request: Request):
    check_rate_limit(request)

    title = (req.task_title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Task title is required.")
    if len(title) > MAX_TASK_TITLE_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Task title must be under {MAX_TASK_TITLE_CHARS} characters.",
        )

    client = get_genai_client()
    model_id = get_model_id()

    prompt = (
        f"Break this intimidating task into zero-friction micro-steps for someone with {req.energy_level} energy "
        f"using a {req.tone} tone.\n"
        f"Task: {title}\n\n"
        "Return JSON with:\n"
        "- two_min_starter: a laughably easy 2-minute physical action to start right now.\n"
        "- micro_steps: 3 to 4 concrete, short next steps (each under 12 words).\n"
        "- pep_talk: 1 short, kind sentence."
    )

    started = time.monotonic()
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TaskSplitResponse,
                temperature=0.4,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            result = response.parsed
            if isinstance(result, dict):
                result = TaskSplitResponse.model_validate(result)
        else:
            result = TaskSplitResponse.model_validate(json.loads(response.text))
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("split_task error type=%s", type(exc).__name__)
        raise _map_genai_error(exc)

    latency_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "split_task ok model=%s latency_ms=%d steps=%d",
        model_id,
        latency_ms,
        len(result.micro_steps),
    )
    return result


@app.post("/api/til-quiz", response_model=QuizResponse)
def til_quiz(req: QuizRequest, request: Request):
    check_rate_limit(request)

    sparks = req.sparks[:10]
    summary = (req.journal_summary or "").strip()[:500]
    if not sparks and not summary:
        raise HTTPException(
            status_code=400,
            detail="Add at least one TIL Spark (or load the 3-Day Demo) to play the Flash Quiz!",
        )

    client = get_genai_client()
    model_id = get_model_id()

    spark_lines = "\n".join(
        f"- {s.topic[:80]}: {s.takeaway[:200]}" for s in sparks if s.topic.strip() or s.takeaway.strip()
    )
    num_q = min(3, max(1, len(sparks) if sparks else 2))
    prompt = (
        f"Create a fun, snappy {num_q}-question multiple-choice flash quiz based on the user's Knowledge Jar sparks below.\n"
        "Smart handling rule:\n"
        "- If a spark contains specific facts, test direct recall or practical application of those exact facts.\n"
        "- If a spark is short or vague (e.g. 'pros of Gemini 4' or 'recursion'), DO NOT ask a shallow meta-question like 'What did you learn?' "
        "and DO NOT invent dubious specs; instead ask a helpful concept/scenario active-recall question about core principles of that topic, "
        "and mention in fun_fact that they can tap 'Deepen with Mochi' to save richer study notes.\n\n"
        "Every question MUST have:\n"
        "- question: concise question under 16 words\n"
        "- option_a, option_b, option_c, option_d: 4 distinct short choices (under 10 words each), with the right answer placed randomly across A/B/C/D\n"
        "- correct_index: integer 0 (A), 1 (B), 2 (C), or 3 (D) matching the right option\n"
        "- fun_fact: 1 short reinforcing sentence\n\n"
        f"User's Knowledge Jar sparks:\n{spark_lines or '(none)'}\n\n"
        f"Recent context:\n{summary or '(none)'}"
    )

    started = time.monotonic()
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_GeminiQuizResponse,
                temperature=0.5,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            raw = response.parsed
            if isinstance(raw, dict):
                raw = _GeminiQuizResponse.model_validate(raw)
        else:
            raw = _GeminiQuizResponse.model_validate(json.loads(response.text))
        questions = [
            QuizQuestion(
                question=q.question,
                options=[q.option_a, q.option_b, q.option_c, q.option_d],
                correct_index=max(0, min(3, int(q.correct_index))),
                fun_fact=q.fun_fact,
            )
            for q in raw.questions[:3]
        ]
        if not questions:
            raise ValueError("Empty quiz returned")
        result = QuizResponse(questions=questions)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("til_quiz error type=%s detail=%s", type(exc).__name__, str(exc)[:180])
        raise _map_genai_error(exc)

    latency_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "til_quiz ok model=%s latency_ms=%d questions=%d",
        model_id,
        latency_ms,
        len(result.questions),
    )
    return result


@app.post("/api/mochi-chat", response_model=MochiChatResponse)
def mochi_chat(req: MochiChatRequest, request: Request):
    check_rate_limit(request)

    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Type a question or pick a study chip for Mochi!")
    if len(msg) > MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Message must be under {MAX_INPUT_CHARS} characters.",
        )

    client = get_genai_client()
    model_id = get_model_id()

    mode_instructions = {
        "chat": "Be Mochi, a warm, clever pocket study & productivity buddy. Keep answers crisp, clear, and actionable.",
        "eli5": "Explain the topic simply like to a curious beginner using a clear everyday analogy and 2-3 short bullet takeaways.",
        "feynman": "Use the Feynman Technique: ask the user to explain the concept in 1 simple sentence, OR if they already tried explaining it, gently praise what's right and fill any missing gap.",
        "study_plan": "Build a realistic 25-minute focused study sprint tailored to the user's energy level and open tasks (break into 3 short time blocks).",
        "deepen": "Expand the user's short/vague TIL spark into 3 crisp, memorable study points AND populate suggested_spark with a sharp, quiz-ready 1-sentence takeaway.",
    }[req.mode]

    tasks_str = ", ".join(t[:80] for t in req.open_tasks[:6]) or "none"
    til_str = (
        f"{req.til_topic[:80]} — {req.til_takeaway[:200]}"
        if (req.til_topic.strip() or req.til_takeaway.strip())
        else "none"
    )
    history_str = "\n".join(
        f"{h.role}: {h.text[:250]}" for h in req.history[-6:]
    )

    prompt = (
        f"You are Mochi 🍙, DayBento's friendly pocket study & daily assistant.\n"
        f"Mode instruction: {mode_instructions}\n"
        f"User context: energy={req.energy_level}, open_tasks=[{tasks_str}], current_TIL=[{til_str}].\n"
        "Rules:\n"
        "- Keep 'reply' concise, visually clean, and under 120 words.\n"
        "- If your reply teaches a concrete concept or sharpens a study topic, populate 'suggested_spark' (topic, takeaway, category) so the user can save it to their Knowledge Jar in 1 click; otherwise set suggested_spark to null.\n"
        "- Provide a short 3-6 word 'follow_up_chip' the user can tap next.\n\n"
        f"Recent chat:\n{history_str or '(new chat)'}\n\n"
        f"User message:\n{msg}"
    )

    started = time.monotonic()
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=MochiChatResponse,
                temperature=0.5,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            result = response.parsed
            if isinstance(result, dict):
                result = MochiChatResponse.model_validate(result)
        else:
            result = MochiChatResponse.model_validate(json.loads(response.text))
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("mochi_chat error type=%s", type(exc).__name__)
        raise _map_genai_error(exc)

    latency_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "mochi_chat ok model=%s mode=%s latency_ms=%d has_spark=%s",
        model_id,
        req.mode,
        latency_ms,
        result.suggested_spark is not None,
    )
    return result


@app.get("/", response_class=HTMLResponse)
def index():
    safe_badge = html.escape(get_badge_text())
    html_path = BASE_DIR / "static" / "index.html"
    return html_path.read_text(encoding="utf-8").replace("__BADGE_TEXT__", safe_badge)
