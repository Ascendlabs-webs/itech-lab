"""Lab 1 + Lab 2 - LLM service with streaming, extraction, RAG /answer, fallback and cache."""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from llm.cache import Cache
from llm.config import load_settings
from llm.extract import ExtractionError, Extractor
from llm.prompts import CHAT_SYSTEM
from llm.providers import build_providers
from llm.router import AllProvidersFailed, Router, StreamInterrupted
from rag.embeddings import Embedder
from rag.pipeline import RAGPipeline
from rag.rerank import Reranker
from rag.store import load_store

ROOT_DIR = Path(__file__).resolve().parent
BONUS_PAGE = ROOT_DIR / "bonus" / "index.html"

CHAT_HISTORY_LIMIT = 10
MAX_MESSAGE_CHARS = 4000
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

settings = load_settings()
cache = Cache(
    ttl_seconds=settings.cache_ttl_seconds,
    max_entries=settings.cache_max_entries,
    path=settings.cache_file,
)
providers = build_providers(settings)
router = Router(
    providers,
    first_token_timeout=settings.first_token_timeout,
    chunk_timeout=settings.provider_timeout,
    temperature=settings.chat_temperature,
)
vector_store = load_store(settings)
rag_pipeline = RAGPipeline(
    settings=settings,
    router=router,
    cache=cache,
    store=vector_store,
    embedder=Embedder(settings),
    reranker=Reranker(settings),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    for provider in providers:
        await provider.aclose()


app = FastAPI(
    title="Lab 2 - LLM & Document RAG Service",
    version="2.0.0",
    description=(
        "Streaming chat, structured extraction, RAG /answer with citations, "
        "provider fallback and caching."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Cache"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatMessage] = Field(default_factory=list)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatMessage] = Field(default_factory=list)


class Citation(BaseModel):
    source: str
    page: int
    quote: str


class AnswerResponse(BaseModel):
    answer: str
    found: bool
    citations: list[Citation]


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _provider_info() -> list[dict]:
    return [
        {"name": provider.name, "model": provider.model}
        for provider in providers
    ]


def _normalized_history(history: list[ChatMessage]) -> list[dict]:
    clipped = history[-CHAT_HISTORY_LIMIT:]
    return [
        {"role": item.role, "content": item.content[:MAX_MESSAGE_CHARS]}
        for item in clipped
    ]


async def _replay_cached(entry: dict):
    text = entry.get("text", "")
    yield _sse(
        {
            "type": "meta",
            "provider": entry.get("provider"),
            "model": entry.get("model"),
            "cached": True,
        }
    )
    for match in re.finditer(r"\S+\s*", text):
        yield _sse({"type": "delta", "text": match.group(0)})
    yield _sse(
        {
            "type": "done",
            "text": text,
            "provider": entry.get("provider"),
            "model": entry.get("model"),
            "latency_ms": 0,
            "cached": True,
        }
    )


async def _stream_chat(messages: list[dict], cache_key: str):
    try:
        async for event in router.stream_chat(messages):
            if event["type"] == "done":
                cache.set(
                    cache_key,
                    {
                        "text": event["text"],
                        "provider": event["provider"],
                        "model": event["model"],
                        "latency_ms": event["latency_ms"],
                    },
                )
            yield _sse(event)
    except AllProvidersFailed as exc:
        yield _sse({"type": "error", "message": str(exc)})
    except StreamInterrupted as exc:
        yield _sse({"type": "error", "message": str(exc)})
    except Exception as exc:
        yield _sse({"type": "error", "message": f"stream failed: {exc}"[:500]})


@app.get("/", include_in_schema=False)
async def home():
    if BONUS_PAGE.exists():
        return FileResponse(BONUS_PAGE)
    return JSONResponse(
        {
            "service": "Lab 2 LLM + RAG service",
            "docs": "/docs",
            "health": "/health",
        }
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "providers": _provider_info(),
        "provider_order": settings.provider_order,
        "cache": cache.stats(),
        "rag_chunks": rag_pipeline.store.count(),
    }


@app.get("/cache/stats")
async def cache_stats():
    return cache.stats()


@app.delete("/cache")
async def clear_cache():
    cache.clear()
    return {"status": "cleared"}


@app.post("/chat")
async def chat(request: ChatRequest):
    history = _normalized_history(request.history)
    cache_key = cache.make_key(
        "chat", {"message": request.message, "history": history}
    )
    cached = cache.get(cache_key)
    if cached:
        return StreamingResponse(
            _replay_cached(cached),
            media_type="text/event-stream",
            headers={**SSE_HEADERS, "X-Cache": "HIT"},
        )

    if not router.providers:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM provider configured. Set GEMINI_API_KEY, "
                "GROQ_API_KEY or NVIDIA_API_KEY."
            ),
        )

    messages = (
        [{"role": "system", "content": CHAT_SYSTEM}]
        + history
        + [{"role": "user", "content": request.message}]
    )
    return StreamingResponse(
        _stream_chat(messages, cache_key),
        media_type="text/event-stream",
        headers={**SSE_HEADERS, "X-Cache": "MISS"},
    )


@app.post("/extract")
async def extract(request: ExtractRequest):
    cache_key = cache.make_key("extract", {"text": request.text})
    cached = cache.get(cache_key)
    if cached:
        return {**cached, "cached": True}

    if not router.providers:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM provider configured. Set GEMINI_API_KEY, "
                "GROQ_API_KEY or NVIDIA_API_KEY."
            ),
        )

    try:
        result = await Extractor(router).execute(request.text)
    except AllProvidersFailed as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    body = {
        "success": True,
        "data": result.data.model_dump(),
        "provider": result.provider,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "attempts": result.attempts,
    }
    cache.set(cache_key, body)
    return {**body, "cached": False}


@app.post("/answer", response_model=AnswerResponse)
async def answer(request: AnswerRequest):
    if not rag_pipeline.router.providers:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM provider configured. Set GEMINI_API_KEY, "
                "GROQ_API_KEY or NVIDIA_API_KEY."
            ),
        )

    history = _normalized_history(request.history)
    try:
        result = await rag_pipeline.answer(
            question=request.question,
            history=history,
        )
    except AllProvidersFailed as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return result.to_api_response()
