"""FastAPI application entry point for the RAG Evaluation Suite.

Run locally:
    uvicorn backend.app:app --reload --port 8000

Interactive API docs are auto-generated at /docs (Requirements 4.4).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router as api_router
from .config import configure_logging, get_settings

configure_logging()
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(
        "RAG Evaluation Suite started (storage=%s, llm_scoring_available=%s)",
        settings.storage_dir,
        bool(settings.anthropic_api_key),
    )
    yield


app = FastAPI(
    title="RAG Evaluation Suite",
    description=(
        "Production-grade evaluation toolkit for RAG systems: retrieval quality, "
        "ranking accuracy, and end-to-end correctness."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness probe."""
    return {"status": "ok", "service": "rag-evaluation-suite", "version": app.version}
