"""FastAPI application.

Run with::

    uvicorn rag_ic.api.main:app --reload

The index and the embedding model are loaded once in the lifespan handler, not per
request — loading e5-small takes a couple of seconds and rebuilding the BM25 index
per request would dominate the latency budget.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_ic.api.origin import origin_is_trusted
from rag_ic.api.rate_limit import RateLimiter
from rag_ic.config import RetrievalStrategy, Settings, get_settings
from rag_ic.logging_setup import configure_logging
from rag_ic.models import AnswerResult, ScoredChunk
from rag_ic.pipeline import RagPipeline, build_pipeline

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 500


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_LENGTH)
    top_k: int | None = Field(default=None, ge=1, le=20)
    strategy: RetrievalStrategy | None = None


class RetrieveResponse(BaseModel):
    question: str
    strategy: str
    sources: list[ScoredChunk]


class ConfigResponse(BaseModel):
    company: str
    company_display_name: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    llm_is_local: bool
    strategy: str
    top_k: int
    chunk_count: int
    document_count: int
    index_built_at: str


class AppState:
    """Holds the single loaded pipeline; ``None`` until startup finishes."""

    pipeline: RagPipeline | None = None
    settings: Settings | None = None
    startup_error: str | None = None
    ask_limiter: RateLimiter | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    state.settings = settings
    state.ask_limiter = (
        RateLimiter(
            capacity=settings.ask_rate_limit_burst,
            refill_per_second=settings.ask_rate_limit_per_minute / 60.0,
        )
        if settings.ask_rate_limit_per_minute > 0
        else None
    )
    try:
        state.pipeline = build_pipeline(settings)
    except Exception as exc:
        # Starting anyway means /api/health can explain the problem in the browser
        # instead of the server dying with a traceback the user never sees.
        state.startup_error = str(exc)
        logger.error("falha ao iniciar o pipeline: %s", exc)
    yield
    state.pipeline = None


app = FastAPI(
    title="RAG-IC — Assistente interno de EPI",
    description="Proof of concept de RAG local para perguntas internas sobre EPI.",
    version="0.1.0",
    lifespan=lifespan,
)


def require_trusted_origin(request: Request) -> None:
    """Refuses a cross-origin call to an endpoint that spends model tokens.

    See :mod:`rag_ic.api.origin` for why this matters most on the GET stream.
    """
    settings = state.settings
    allowed = [part.strip() for part in (settings.allowed_origins if settings else "").split(",")]
    if not origin_is_trusted(
        origin=request.headers.get("origin"),
        host=request.headers.get("host"),
        allowed_origins=[origin for origin in allowed if origin],
    ):
        raise HTTPException(status_code=403, detail="origem não permitida")


def require_ask_budget(request: Request) -> None:
    """Charges one token to the caller's address before generation starts.

    Retrieval-only endpoints are deliberately excluded: they cost no tokens and
    are the tool used to inspect the index by hand.
    """
    limiter = state.ask_limiter
    if limiter is None:
        return

    key = request.client.host if request.client else "unknown"
    decision = limiter.check(key)
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail="muitas perguntas em pouco tempo; tente de novo em instantes",
            headers={"Retry-After": str(decision.retry_after_seconds)},
        )


def require_pipeline() -> RagPipeline:
    if state.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=state.startup_error or "pipeline não inicializado",
        )
    return state.pipeline


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok" if state.pipeline is not None else "degraded",
        "error": state.startup_error,
    }


@app.get("/api/config", response_model=ConfigResponse)
async def config() -> ConfigResponse:
    pipeline = require_pipeline()
    settings = state.settings
    assert settings is not None
    manifest = pipeline.retriever.index.manifest
    return ConfigResponse(
        company=settings.company,
        company_display_name=settings.company_display_name,
        embedding_model=manifest.embedding_model,
        llm_provider=pipeline.llm.name,
        llm_model=pipeline.llm.model,
        llm_is_local=pipeline.llm.is_local,
        strategy=settings.retrieval_strategy,
        top_k=settings.top_k,
        chunk_count=manifest.chunk_count,
        document_count=manifest.document_count,
        index_built_at=manifest.built_at,
    )


@app.post(
    "/api/ask",
    response_model=AnswerResult,
    dependencies=[Depends(require_trusted_origin), Depends(require_ask_budget)],
)
async def ask(request: AskRequest) -> AnswerResult:
    """Blocking variant: one JSON response with the answer and its sources."""
    pipeline = require_pipeline()
    return await pipeline.answer(request.question, request.top_k, request.strategy)


@app.get("/api/retrieve", response_model=RetrieveResponse)
async def retrieve(
    q: str = Query(min_length=3, max_length=MAX_QUESTION_LENGTH),
    top_k: int | None = Query(default=None, ge=1, le=20),
    strategy: RetrievalStrategy | None = None,
) -> RetrieveResponse:
    """Retrieval only — no tokens spent. Useful for inspecting the index by hand."""
    pipeline = require_pipeline()
    settings = state.settings
    assert settings is not None
    sources = pipeline.retrieve(q, top_k, strategy)
    return RetrieveResponse(
        question=q,
        strategy=strategy or settings.retrieval_strategy,
        sources=sources,
    )


def _sse(event: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get(
    "/api/ask/stream",
    dependencies=[Depends(require_trusted_origin), Depends(require_ask_budget)],
)
async def ask_stream(
    q: str = Query(min_length=3, max_length=MAX_QUESTION_LENGTH),
    top_k: int | None = Query(default=None, ge=1, le=20),
    strategy: RetrievalStrategy | None = None,
) -> StreamingResponse:
    """Server-Sent Events. GET because that is what ``EventSource`` speaks."""
    pipeline = require_pipeline()

    async def event_stream() -> AsyncIterator[str]:
        async for event in pipeline.answer_stream(q, top_k, strategy):
            yield _sse(event.event, event.data)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        # `no-store` as well as `no-cache`: an answer is specific to its
        # question, and a shared cache must not keep or replay it.
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _web_dir() -> Path:
    """The static UI directory, resolved per request.

    The mount used to be registered at import time and only if the directory
    happened to exist then — so importing this module had a side effect (reading
    `.env` and validating settings) that ran before logging was configured, and a
    UI directory created after import was never served. Resolving it here keeps
    module import inert and makes the routes unconditional.
    """
    settings = state.settings or get_settings()
    return settings.web_dir.resolve()


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    page = _web_dir() / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="interface web não encontrada")
    return FileResponse(page)


@app.get("/static/{asset:path}", include_in_schema=False)
async def static_asset(asset: str) -> FileResponse:
    """Serves `web/` with the traversal check written out explicitly.

    `StaticFiles` would also refuse `..`, but it is constructed once from a
    directory chosen at import; this route resolves the root per request and
    checks containment itself, which is the property worth being able to read.
    """
    root = _web_dir()
    target = (root / asset).resolve()

    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="arquivo não encontrado")

    return FileResponse(target)
