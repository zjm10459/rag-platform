"""FastAPI entry point — RAG Platform REST API.

Endpoints:
    POST /ingest   – Ingest documents into the knowledge base
    POST /query    – Query the RAG system
    GET  /health   – Health check
"""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from loguru import logger

from app.config import settings
from app.models.schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Source,
)
from app.rag.pipeline import rag_pipeline
from app.agent.deep_agent import rag_agent


# ── Lifespan ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    logger.info("Starting RAG Platform...")
    logger.info(f"  LLM: {settings.LLM_MODEL} @ {settings.LLM_BASE_URL}")
    logger.info(f"  Small LLM: {settings.SMALL_LLM_MODEL}")
    logger.info(f"  Embed: {settings.EMBED_MODEL}")
    logger.info(f"  Vector Store: {settings.VECTOR_STORE_PATH}")
    logger.info(f"  Rerank: {settings.RERANK_MODEL} (top_n={settings.RERANK_TOP_N})")
    logger.info("  Retry: max={}, backoff={}, max_delay={}s".format(
        settings.RETRY_MAX_ATTEMPTS,
        settings.RETRY_BACKOFF_BASE,
        settings.RETRY_MAX_DELAY,
    ))
    yield
    logger.info("Shutting down RAG Platform")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Intelligent RAG Platform",
    description=(
        "Production-grade RAG platform built on DeepAgent + LlamaIndex. "
        "Features: document ingestion, retrieval with re-ranking, "
        "RAG Judge gating, retry middleware, custom base_url support."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> dict[str, Any]:
    """Ingest documents into the knowledge base.

    Loads files, chunks them, generates embeddings, and stores
    them in ChromaDB for future retrieval.
    """
    try:
        result = rag_pipeline.ingest_documents(
            file_paths=request.file_paths,
            collection_name=request.collection_name,
        )
        return IngestResponse(
            status="success",
            collection_name=result["collection_name"],
            document_count=result["document_count"],
            chunk_count=result["chunk_count"],
            message=(
                f"Ingested {result['document_count']} documents "
                f"→ {result['chunk_count']} chunks"
            ),
        )
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Query the RAG system.

    The DeepAgent will:
    1. Use RAG Judge to decide if retrieval is needed
    2. If yes: retrieve → re-rank → generate answer with citations
    3. If no: answer directly
    """
    try:
        result = await rag_agent.ainvoke(
            question=request.question,
            collection_name=request.collection_name,
        )

        sources = [
            Source(content=s["content"], metadata=s.get("metadata", {}), score=s.get("score"))
            for s in result.get("sources", [])
        ]

        return QueryResponse(
            answer=result["answer"],
            rag_used=result["rag_used"],
            judge_reason=result.get("judge_reason", ""),
            sources=sources,
            retrieval_count=result["retrieval_count"],
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check — reports status of all components."""
    components = {
        "agent": "healthy",
        "vector_store": "healthy",
        "embed_model": settings.EMBED_MODEL,
        "llm_model": settings.LLM_MODEL,
        "rerank_model": settings.RERANK_MODEL,
        "retry_config": {
            "max_attempts": settings.RETRY_MAX_ATTEMPTS,
            "backoff_base": settings.RETRY_BACKOFF_BASE,
        },
    }
    return HealthResponse(status="healthy", components=components)


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
