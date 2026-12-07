"""Chat page for Ankith's assistant.

The browser talks to two routes: GET / serves the page, POST /api/chat answers
one question. Retrieval and the hosted model call live in rag.py.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Hugging Face sets SPACE_ID. ZeroGPU must see this import before the
# embedding library is loaded.
_ON_SPACE = bool(os.getenv("SPACE_ID"))
if _ON_SPACE:
    import spaces

from rag import ROOT, answer_question, ensure_index

RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "8"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
FOLLOW_UP = re.compile(
    r"\b(that|this|it|those|them|more about|tell me more|what about)\b",
    re.IGNORECASE,
)
PAGE = ROOT / "static" / "index.html"


class RateLimiter:
    """A fixed window of timestamps per visitor IP."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window_seconds:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True


class HistoryTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryTurn] = Field(default_factory=list)


limiter = RateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS)
app = FastAPI(title="Ankith's Assistant")

# A portfolio site on another domain can call /api/chat.
# Set ALLOWED_ORIGINS=https://your-site.dev to lock it to that site.
_origins = [item.strip() for item in os.getenv("ALLOWED_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _visitor(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "anonymous"


def _prior_question(message: str, history: list[HistoryTurn]) -> str | None:
    words = message.split()
    if len(words) > 4 and not FOLLOW_UP.search(message):
        return None
    for turn in reversed(history):
        if turn.role == "user" and turn.content.strip():
            return turn.content.strip()
    return None


@app.get("/")
def page() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request) -> dict[str, str]:
    question = body.message.strip()
    if not question:
        return {"reply": "Ask a question about Ankith."}

    visitor = _visitor(request)
    if not limiter.allow(visitor):
        return {
            "reply": (
                f"Too many questions in the last {RATE_LIMIT_WINDOW_SECONDS} seconds. "
                "Wait a moment and try again. This keeps the free API quota available."
            )
        }

    result = answer_question(
        question,
        prior_user_question=_prior_question(question, body.history),
    )
    return {"reply": result.text}


def _prior_from_history(message: str, history) -> str | None:
    """Same short-follow-up rule as the local page, for Gradio's history list."""
    words = message.split()
    if len(words) > 4 and not FOLLOW_UP.search(message):
        return None
    for turn in reversed(history or []):
        content = ""
        role = "user"
        if isinstance(turn, dict):
            role = str(turn.get("role") or "")
            content = turn.get("content") or ""
        elif isinstance(turn, (list, tuple)) and turn:
            content = turn[0] or ""
        if role == "user" and isinstance(content, str) and content.strip():
            return content.strip()
    return None


if _ON_SPACE:
    import gradio as gr

    def respond(message, history):
        question = (message or "").strip()
        if not question:
            return "Ask a question about Ankith."
        result = answer_question(
            question,
            prior_user_question=_prior_from_history(question, history),
        )
        return result.text

    # ZeroGPU will not start unless one Gradio button uses the GPU.
    # The chat itself stays on the CPU so a greeting does not spend the free allowance.
    @spaces.GPU(duration=5)
    def gpu_ready(ping):
        return ping or "ready"

    try:
        ensure_index()
    except Exception as exc:
        print(f"Index will be built on the first question: {exc}")

    demo = gr.ChatInterface(
        respond,
        title="Ankith's Assistant",
        description="Ask about Ankith, or ask anything else.",
    )
    with demo:
        with gr.Row(visible=False):
            ping_in = gr.Textbox()
            ping_out = gr.Textbox()
            ping_btn = gr.Button()
            ping_btn.click(gpu_ready, inputs=ping_in, outputs=ping_out)


if __name__ == "__main__":
    if _ON_SPACE:
        try:
            demo.launch(ssr_mode=False)
        except TypeError:
            demo.launch()
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
